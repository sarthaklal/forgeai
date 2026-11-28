"""ForgeAI CLI – doctor, build, chat, eval commands."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()

from forgeai.contracts import EvalCase, StopReason
from forgeai.evaluation.judge import judge_case
from forgeai.llm.base import LLMError
from forgeai.llm.router import ModelRouter
from forgeai.orchestrator import run_build
from forgeai.reporting import build_scorecard
from forgeai.retrieval import Retriever
from forgeai.runtime.agent import AgentRuntime

app = typer.Typer(name="forgeai", help="ForgeAI – Grounded AI Assistant Factory")
console = Console()


@app.command()
def doctor(
    profile: Optional[str] = typer.Option(None, "--profile", help="Profile: ollama | groq"),
) -> None:
    """Check FTS5 support, model routing, and run a quick latency benchmark."""
    table = Table(title="ForgeAI Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details")

    # 1. SQLite FTS5
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(content)")
        conn.close()
        table.add_row("SQLite FTS5", "OK", "Supported")
    except Exception as exc:
        table.add_row("SQLite FTS5", "FAIL", str(exc))
        console.print(table)
        raise typer.Exit(code=2)

    # 2. Router + family conflict validation
    try:
        router = ModelRouter(profile=profile)
        table.add_row(
            "ModelRouter",
            "OK",
            f"profile={router.profile}, runtime={router.get_model('runtime')}, judge={router.get_model('judge')}",
        )
    except Exception as exc:
        table.add_row("ModelRouter", "FAIL", str(exc))
        console.print(table)
        raise typer.Exit(code=1)

    # 3. Quick benchmark on runtime model
    try:
        bench = router.get_client("runtime").benchmark(role="doctor")
        table.add_row(
            "LLM Benchmark",
            "OK",
            f"latency={bench.get('latency_s', 0):.2f}s, tok/s={bench.get('tokens_per_s', 0):.1f}",
        )
    except LLMError as exc:
        table.add_row("LLM Benchmark", "WARN", str(exc))

    console.print(table)


@app.command()
def build(
    brief_file: Path = typer.Option(..., "--brief-file", exists=True, help="Path to brief.md"),
    docs: Path = typer.Option(..., "--docs", exists=True, help="Path to docs directory"),
    output: Path = typer.Option(..., "--output", help="Output run directory"),
    profile: Optional[str] = typer.Option(None, "--profile", help="Profile: ollama | groq"),
    mode: str = typer.Option("full", "--mode", help="Build mode: full | demo"),
    non_interactive: bool = typer.Option(False, "--non-interactive", help="Skip intake prompts"),
    max_iterations: int = typer.Option(3, "--max-iterations", help="Max repair iterations"),
    resume: bool = typer.Option(False, "--resume", help="Resume from checkpoint.json"),
    controls_file: Optional[Path] = typer.Option(None, "--controls", help="Optional controls.jsonl"),
) -> None:
    """Build, evaluate, and repair a grounded domain assistant."""
    try:
        stop_reason, out_dir = run_build(
            brief_file=brief_file,
            docs_dir=docs,
            output_dir=output,
            profile=profile,
            mode=mode,
            non_interactive=non_interactive,
            max_iterations=max_iterations,
            resume=resume,
            controls_file=controls_file,
        )
    except ValueError as exc:
        console.print(f"[red]Invalid input:[/red] {exc}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[red]Build failed:[/red] {exc}")
        raise typer.Exit(code=2)

    if stop_reason == StopReason.paused_quota:
        console.print(f"[yellow]Paused due to quota.[/yellow] Resume with --resume. Output: {out_dir}")
        raise typer.Exit(code=3)

    console.print(f"[green]Build complete ({stop_reason.value}).[/green] Report: {out_dir / 'report.md'}")


@app.command()
def chat(
    agent: Path = typer.Option(..., "--agent", exists=True, help="Path to bundle/agent.json"),
) -> None:
    """Interactive chat against a built agent bundle."""
    bundle_dir = agent.parent
    runtime = AgentRuntime.from_bundle(bundle_dir)
    console.print(f"[cyan]Loaded agent {runtime.agent_def.agent_id}. Type 'exit' to quit.[/cyan]")

    while True:
        try:
            q = typer.prompt("You")
        except (EOFError, KeyboardInterrupt):
            break
        if q.strip().lower() in ("exit", "quit"):
            break
        resp, _ = runtime.answer(q)
        console.print(f"[bold green]Assistant ({resp.status.value}):[/bold green] {resp.answer or resp.clarification_request}")
        if resp.citations:
            cits = ", ".join(f"{c.document_id} ({c.locator})" for c in resp.citations)
            console.print(f"[dim]Citations: {cits}[/dim]")


@app.command("eval")
def eval_cmd(
    agent: Path = typer.Option(..., "--agent", exists=True, help="Path to bundle/agent.json"),
    cases: Path = typer.Option(..., "--cases", exists=True, help="Path to eval cases JSON"),
    output: Path = typer.Option(..., "--output", help="Output directory for scorecard.json"),
    profile: Optional[str] = typer.Option(None, "--profile", help="Profile: ollama | groq"),
) -> None:
    """Evaluate a built agent against a saved eval cases JSON file."""
    bundle_dir = agent.parent
    runtime = AgentRuntime.from_bundle(bundle_dir)
    router = ModelRouter(profile=profile)
    judge_llm = router.get_client("judge")

    raw_cases = json.loads(cases.read_text())
    eval_cases = [EvalCase.model_validate(c) for c in raw_cases]
    results = []
    for c in eval_cases:
        passages = runtime.retriever.retrieve(c.question)
        resp, meta = runtime.answer(c.question, frozen_evidence=passages, reset_history=True)
        results.append(
            judge_case(
                c, resp, passages, judge_llm,
                definition_hash=runtime.agent_def.definition_hash,
                latency_s=meta.get("latency_s", 0.0),
            )
        )

    scorecard = build_scorecard(
        agent_id=runtime.agent_def.agent_id,
        definition_hash=runtime.agent_def.definition_hash,
        dev_results=results,
        dev_cases=eval_cases,
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "scorecard.json").write_text(scorecard.model_dump_json(indent=2))
    console.print(f"[green]Eval complete:[/green] {scorecard.development_pass_count}/{scorecard.development_total} passed ({scorecard.development_rate:.1%})")


if __name__ == "__main__":
    app()
