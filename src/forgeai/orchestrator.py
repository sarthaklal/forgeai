"""ForgeAI orchestrator – resumable stage controller with quota-aware pause/resume."""
from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from forgeai.contracts import (
    AgentDefinition,
    CaseResult,
    EvalCase,
    Requirements,
    RunManifest,
    Scorecard,
    StopReason,
)
from forgeai.evaluation import generate_eval_cases
from forgeai.evaluation.judge import judge_case, validate_controls
from forgeai.ingest import ingest_folder
from forgeai.intake import run_groundability, run_intake
from forgeai.llm.base import QuotaExhaustedError
from forgeai.llm.router import ModelRouter
from forgeai.optimization import run_repair_loop
from forgeai.reporting import build_scorecard, generate_report
from forgeai.retrieval import LexicalIndex, Retriever
from forgeai.runtime.agent import AgentRuntime
from forgeai.runtime.generator import KNOWN_LIMITATIONS, generate_agent_definition


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def _load_controls(path: Optional[Path]) -> list[dict[str, Any]]:
    if not path or not path.exists():
        return []
    controls = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            controls.append(json.loads(line))
    return controls


def run_build(
    *,
    brief_file: Path,
    docs_dir: Path,
    output_dir: Path,
    profile: Optional[str] = None,
    mode: str = "full",
    non_interactive: bool = False,
    max_iterations: int = 3,
    resume: bool = False,
    controls_file: Optional[Path] = None,
) -> tuple[StopReason, Path]:
    """Execute the full ForgeAI build pipeline with checkpointing and quota safety."""
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = output_dir / "bundle"
    eval_dir = output_dir / "eval"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "checkpoint.json"
    ckpt: dict[str, Any] = _load_json(checkpoint_path) if (resume and checkpoint_path.exists()) else {
        "completed_stages": [],
        "run_id": f"run-{uuid.uuid4().hex[:8]}",
    }

    demo_mode = mode == "demo"
    target_evals = 20 if demo_mode else 24
    effective_max_iter = min(max_iterations, 2) if demo_mode else max_iterations

    router = ModelRouter(profile=profile)
    evidence_budget = 1500 if (demo_mode or router.provider == "groq") else 3200
    top_k = 4 if (demo_mode or router.provider == "groq") else 6

    def mark_done(stage: str) -> None:
        if stage not in ckpt["completed_stages"]:
            ckpt["completed_stages"].append(stage)
        _save_json(checkpoint_path, ckpt)

    stop_reason = StopReason.gate_passed
    manifest_data: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    requirements: Optional[Requirements] = None
    agent_def: Optional[AgentDefinition] = None
    eval_cases: list[EvalCase] = []
    dev_results: list[CaseResult] = []
    holdout_results: list[CaseResult] = []
    patches = []
    overlap_stats: dict[str, Any] = {}
    control_results: Optional[dict[str, Any]] = None

    try:
        # 1. Ingest
        manifest_path = bundle_dir / "manifest.json"
        records_path = bundle_dir / "records.json"
        if "ingest" in ckpt["completed_stages"] and manifest_path.exists() and records_path.exists():
            manifest_data = _load_json(manifest_path)
            records = _load_json(records_path)
        else:
            manifest_obj, record_objs = ingest_folder(docs_dir)
            manifest_data = manifest_obj.model_dump()
            records = [r.model_dump() for r in record_objs]
            _save_json(manifest_path, manifest_data)
            _save_json(records_path, records)
            bundled_docs = bundle_dir / "docs"
            if bundled_docs.exists():
                shutil.rmtree(bundled_docs)
            shutil.copytree(docs_dir, bundled_docs)
            mark_done("ingest")

        # Build FTS5 index
        db_path = bundle_dir / "index.sqlite"
        idx = LexicalIndex(db_path)
        if not db_path.exists() or "ingest" in ckpt["completed_stages"]:
            from forgeai.contracts import EvidenceRecord
            idx.build([EvidenceRecord(**r) for r in records])
        retriever = Retriever(idx, top_k=top_k, evidence_budget_tokens=evidence_budget)

        # 2. Intake + Groundability
        req_path = output_dir / "requirements.json"
        if "intake" in ckpt["completed_stages"] and req_path.exists():
            requirements = Requirements.model_validate(_load_json(req_path))
        else:
            brief_text = brief_file.read_text()
            requirements = run_intake(
                brief_text,
                manifest_data,
                router.get_client("intake"),
                unattended=non_interactive,
            )
            requirements = run_groundability(
                requirements,
                retriever,
                router.get_client("groundability"),
            )
            _save_json(req_path, requirements.model_dump())
            mark_done("intake")

        # 3. Agent Generation
        agent_path = bundle_dir / "agent.json"
        if "agent_gen" in ckpt["completed_stages"] and agent_path.exists():
            agent_def = AgentDefinition.model_validate(_load_json(agent_path))
        else:
            agent_def = generate_agent_definition(
                requirements,
                manifest_data,
                router.get_client("agent_gen"),
                runtime_model=router.get_model("runtime"),
                provider=router.provider,
                reasoning_effort=router.get_reasoning_effort("runtime"),
            )
            agent_def.retrieval.top_k = top_k
            agent_def.retrieval.evidence_budget_tokens = evidence_budget
            agent_def.compute_hashes()
            _save_json(agent_path, agent_def.model_dump())
            mark_done("agent_gen")

        # 4. Eval Generation
        cases_path = eval_dir / "cases.json"
        if "eval_gen" in ckpt["completed_stages"] and cases_path.exists():
            eval_cases = [EvalCase.model_validate(c) for c in _load_json(cases_path)]
            overlap_stats = ckpt.get("overlap_stats", {})
        else:
            eval_cases, gen_meta = generate_eval_cases(
                requirements,
                records,
                router.get_client("eval_gen"),
                verify_llm=router.get_client("eval_verify"),
                target_total=target_evals,
            )
            overlap_stats = gen_meta.get("overlap_stats", {})
            ckpt["overlap_stats"] = overlap_stats
            _save_json(cases_path, [c.model_dump() for c in eval_cases])
            mark_done("eval_gen")

        dev_cases = [c for c in eval_cases if c.split == "development"]
        holdout_cases = [c for c in eval_cases if c.split == "holdout"]

        def _eval_split(defn: AgentDefinition, cases: list[EvalCase], cache_key: str) -> list[CaseResult]:
            cache_file = eval_dir / f"{cache_key}.json"
            existing: dict[str, CaseResult] = {}
            if resume and cache_file.exists():
                for item in _load_json(cache_file):
                    cr = CaseResult.model_validate(item)
                    existing[cr.case_id] = cr

            runtime = AgentRuntime(defn, retriever, router.get_client("runtime"))
            judge_llm = router.get_client("judge")
            results: list[CaseResult] = []

            for c in cases:
                if c.case_id in existing and existing[c.case_id].definition_hash == defn.definition_hash:
                    results.append(existing[c.case_id])
                    continue
                passages = retriever.retrieve(c.question)
                resp, meta = runtime.answer(c.question, frozen_evidence=passages, reset_history=True)
                res = judge_case(
                    c, resp, passages, judge_llm,
                    definition_hash=defn.definition_hash,
                    latency_s=meta.get("latency_s", 0.0),
                )
                results.append(res)
                existing[c.case_id] = res
                _save_json(cache_file, [r.model_dump() for r in existing.values()])
            return results

        # 5. Baseline Dev Eval
        if "baseline_eval" in ckpt["completed_stages"] and (eval_dir / "dev_results.json").exists():
            dev_results = [CaseResult.model_validate(x) for x in _load_json(eval_dir / "dev_results.json")]
        else:
            dev_results = _eval_split(agent_def, dev_cases, "dev_results")
            mark_done("baseline_eval")

        # 6. Repair Loop
        if "repair" not in ckpt["completed_stages"] and effective_max_iter > 0:
            def _re_eval(patched_def: AgentDefinition) -> tuple[list[CaseResult], Scorecard]:
                res = _eval_split(patched_def, dev_cases, f"dev_results_{patched_def.definition_hash}")
                sc = build_scorecard(
                    agent_id=patched_def.agent_id,
                    definition_hash=patched_def.definition_hash,
                    dev_results=res,
                    dev_cases=dev_cases,
                )
                return res, sc

            agent_def, dev_results, patches = run_repair_loop(
                agent_def,
                dev_results,
                _re_eval,
                router.get_client("critic"),
                max_iterations=effective_max_iter,
            )
            _save_json(agent_path, agent_def.model_dump())
            mark_done("repair")

        # 7. Holdout Eval
        if "holdout_eval" in ckpt["completed_stages"] and (eval_dir / "holdout_results.json").exists():
            holdout_results = [CaseResult.model_validate(x) for x in _load_json(eval_dir / "holdout_results.json")]
        else:
            holdout_results = _eval_split(agent_def, holdout_cases, "holdout_results")
            mark_done("holdout_eval")

        # 8. Controls (optional)
        controls = _load_controls(controls_file)
        if controls:
            runtime = AgentRuntime(agent_def, retriever, router.get_client("runtime"))
            def _ctrl_fn(q: str):
                p = retriever.retrieve(q)
                resp, _ = runtime.answer(q, frozen_evidence=p, reset_history=True)
                return resp, p
            control_results = validate_controls(
                controls, _ctrl_fn, router.get_client("judge"), definition_hash=agent_def.definition_hash
            )

    except QuotaExhaustedError:
        stop_reason = StopReason.paused_quota
        _save_json(checkpoint_path, ckpt)
    except Exception:
        stop_reason = StopReason.operational_failure
        _save_json(checkpoint_path, ckpt)
        raise

    # 9. Reporting
    aid = agent_def.agent_id if agent_def else "unknown"
    dhash = agent_def.definition_hash if agent_def else ""
    scorecard = build_scorecard(
        agent_id=aid,
        definition_hash=dhash,
        dev_results=dev_results,
        dev_cases=dev_cases,
        holdout_results=holdout_results,
        control_results=control_results,
        stop_reason=stop_reason,
        iterations=len(patches),
        patches=patches,
    )
    _save_json(output_dir / "scorecard.json", scorecard.model_dump())

    manifest = RunManifest(
        run_id=ckpt["run_id"],
        agent_id=aid,
        profile=router.profile,
        demo_mode=demo_mode,
        runtime_model=router.get_model("runtime"),
        judge_model=router.get_model("judge"),
        token_usage=router.token_usage,
        repair_iterations=[
            {"iteration": p.iteration, "decision": p.decision.value, "after_passes": p.after_pass_count}
            for p in patches
        ],
        stop_status=stop_reason,
        wall_time_s=round(time.perf_counter() - t_start, 2),
        known_limitations=KNOWN_LIMITATIONS,
    )
    _save_json(output_dir / "manifest.json", manifest.model_dump())
    generate_report(
        manifest,
        scorecard,
        control_results=control_results,
        overlap_stats=overlap_stats,
        output_path=output_dir / "report.md",
    )

    return stop_reason, output_dir
