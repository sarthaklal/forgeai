# ForgeAI

A CLI-first factory that turns a brief and a document folder into a runnable, evaluated agent.

## Quick Start

```bash
uv sync --locked
uv run forgeai doctor
uv run forgeai build --brief-file demos/hr-policy/brief.md --docs demos/hr-policy/docs \
  --output runs/hr-policy --non-interactive --max-iterations 3
uv run forgeai chat --agent runs/hr-policy/bundle/agent.json
uv run forgeai eval --agent runs/hr-policy/bundle/agent.json \
  --cases runs/hr-policy/evals/development.jsonl --output runs/hr-policy/replay
```

## Requirements

- Python 3.12+
- uv
- Ollama with `qwen2.5:7b` (runtime/intake/generation) and `gemma3:4b` (judge)

## Architecture

See `plan.md` for the full implementation plan. The pipeline:

1. **Ingest** – Parse PDFs, CSV, Markdown, plain text; build stable locators
2. **Intake** – Extract scope, ask clarifying questions, assess groundability
3. **Generate** – Emit validated agent definition + eval cases
4. **Evaluate** – Deterministic checks + semantic judge with repeat-judging
5. **Optimize** – Critic diagnosis, bounded patch, noise-aware promotion/rollback
6. **Report** – Honest scorecard with confidence intervals and known limitations

## Demos

- `demos/hr-policy/` – HR policy assistant (leave, approvals, reimbursements)
- `demos/ship-spares/` – Ship-spares procurement assistant (SKU lookup + cost calc)
