<div align="center">

# ForgeAI

**A CLI-first Grounded AI Assistant Factory that compiles domain briefs and raw documents into evaluated, citation-backed, production-ready web agents.**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](src/forgeai/server.py)
[![Typer CLI](https://img.shields.io/badge/CLI-Typer-111827?style=for-the-badge&logo=gnubash&logoColor=white)](src/forgeai/cli.py)
[![SQLite FTS5](https://img.shields.io/badge/Retrieval-SQLite%20FTS5-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](src/forgeai/retrieval/__init__.py)
[![Inference](https://img.shields.io/badge/LLM-Groq%20%7C%20Ollama-F55036?style=for-the-badge)](models.yaml)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](Dockerfile)
[![Render](https://img.shields.io/badge/Deployed-Render-46E3B7?style=for-the-badge&logo=render&logoColor=111)](https://forgeai-opdg.onrender.com)
[![CI](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?style=for-the-badge&logo=github-actions&logoColor=white)](#cicd-pipelines)
[![Tests](https://img.shields.io/badge/Tests-21%20passed-22C55E?style=for-the-badge&logo=pytest&logoColor=white)](tests/)

**[Live Web Chat UI](https://forgeai-opdg.onrender.com)** • **[Interactive API Docs](https://forgeai-opdg.onrender.com/docs)** • **[Health Check](https://forgeai-opdg.onrender.com/health)**

</div>

ForgeAI takes an unstructured domain brief and a folder of source documents (`PDF`, `CSV`, `Markdown`, `TXT`), interviews/assesses groundability, synthesizes a grounded agent bundle, mines & verifies stratified evaluation suites, runs bounded critic-patch repairs with noise-aware rollback, and deploys the verified assistants behind a fast Web Chat UI & REST API.

---

## Table of Contents

1. [What ForgeAI Does](#what-forgeai-does)
2. [Production Deployment](#production-deployment)
3. [Quick Start & Local Development](#quick-start--local-development)
4. [Architecture Overview](#architecture-overview)
5. [The Resumable Factory Pipeline](#the-resumable-factory-pipeline)
6. [Deployed Demo Assistants & Benchmarks](#deployed-demo-assistants--benchmarks)
7. [Configuration & Environment Variables](#configuration--environment-variables)
8. [CI/CD Pipelines](#cicd-pipelines)
9. [Repository Index](#repository-index)

---

## What ForgeAI Does

ForgeAI turns a document corpus into an evaluated assistant with strict anti-hallucination guarantees:

```mermaid
flowchart TD
    subgraph S1["1. Build Agent Bundle"]
        direction LR
        IN["Brief + Docs"] --> ING["Ingest & FTS5 Index"] --> INT["Intake & Groundability"] --> GEN["Agent Bundle"]
    end

    subgraph S2["2. Evaluate & Self-Repair Loop (Quota-Resumable)"]
        direction LR
        EG["Eval Gen + Verifier"] --> EV["Gates + Judge"] --> CR{"Pass >= 90%?"}
        CR -- "No" --> PAT["Critic & Patch"] --> PR{"Gain >= +2?"}
        PR -- "Promote" --> EV
    end

    subgraph S3["3. Verify & Serve"]
        direction LR
        HO["Holdout & Wilson CI"] --> UI["FastAPI Web UI & CLI"]
    end

    S1 --> S2
    CR -- "Yes" --> S3
    PR -- "Rollback" --> S3

    style IN fill:#1e293b,stroke:#38bdf8,color:#f8fafc
    style GEN fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    style EV fill:#0f172a,stroke:#a855f7,color:#f8fafc
    style UI fill:#064e3b,stroke:#22c55e,color:#ecfdf5
```

### Core Guarantees
- **Strict Grounding & Exact Citations:** Every claim is constrained to retrieved source passages with `document_id` and section/row locators (`leave_policy.md • Annual Leave`, `catalogue.csv • row:5`).
- **Cross-Family Judge Isolation:** Role routing in [`models.yaml`](models.yaml) enforces that `judge` never shares a model family with `runtime`, and `eval_verify` never shares a family with `eval_gen`.
- **Deterministic + Semantic Verification:** Runs hard deterministic gates (citation provenance, exact SKU/policy ID matching, wrong-refusal checks) before semantic judging with repeat-judging on borderline cases.
- **Resumable & Quota-Aware:** Checkpoints every stage (`checkpoint.json`) and per-case eval result; tracks daily token budgets in SQLite and cleanly pauses with exit code `3` (`paused_quota`) for `--resume`.
- **Hybrid Inference Profiles:** Runs locally via **Ollama** (`qwen2.5:7b` + `gemma3:4b`) or in the cloud via **Groq** (`openai/gpt-oss-120b` + `qwen/qwen3.8-27b`).

---

## Production Deployment

| Component | Platform | Status | Endpoint |
|-----------|----------|--------|----------|
| **Web Chat UI** | Render (Docker) | Live | [`https://forgeai-opdg.onrender.com`](https://forgeai-opdg.onrender.com) |
| **Swagger / OpenAPI** | Render (FastAPI) | Live | [`/docs`](https://forgeai-opdg.onrender.com/docs) |
| **Loaded Agents & Scorecards** | Render (FastAPI) | Live | [`/api/agents`](https://forgeai-opdg.onrender.com/api/agents) |
| **Health Probe** | Render | Live | [`/health`](https://forgeai-opdg.onrender.com/health) |

---

## Quick Start & Local Development

### 1. Prerequisites
- **Python 3.12+**
- **`uv`** package manager
- Either a **`GROQ_API_KEY`** (cloud inference) or local **Ollama** (`qwen2.5:7b` + `gemma3:4b`)

### 2. Install Dependencies & Verify Environment
```bash
git clone https://github.com/sarthaklal/forgeai.git
cd forgeai
cp .env.example .env   # add GROQ_API_KEY for hosted inference

uv sync --frozen
uv run forgeai doctor --profile groq
uv run pytest -v
```

### 3. Build, Evaluate & Chat via CLI
```bash
# Build & evaluate an agent end-to-end (unattended demo mode)
uv run forgeai build \
  --brief-file demos/hr-policy/brief.md \
  --docs demos/hr-policy/docs \
  --output demos/hr-policy/run \
  --mode demo \
  --non-interactive \
  --profile groq \
  --controls demos/hr-policy/controls.jsonl

# Resume an interrupted or quota-paused build
uv run forgeai build \
  --brief-file demos/hr-policy/brief.md \
  --docs demos/hr-policy/docs \
  --output demos/hr-policy/run \
  --mode demo --non-interactive --resume --profile groq

# Interactive terminal chat against a built bundle
uv run forgeai chat --agent demos/hr-policy/run/bundle/agent.json
```

### 4. Run the Web UI Locally or via Docker
```bash
# Local FastAPI server
uv run uvicorn forgeai.server:app --host 0.0.0.0 --port 8000

# Or Docker container
docker build -t forgeai .
docker run -p 8000:8000 -e GROQ_API_KEY=gsk_... forgeai
```

Then open [`http://localhost:8000`](http://localhost:8000).

---

## Architecture Overview

ForgeAI is structured as a modular 4-layer system with strict Pydantic v2 contracts between every stage:

```mermaid
sequenceDiagram
    actor User as User / Reviewer
    participant API as FastAPI UI (/api/chat)
    participant DB as SQLite FTS5 Index
    participant LLM as ModelRouter (Groq / Ollama)

    User->>API: Ask domain question
    API->>DB: Stopword filter + BM25 + exact SKU boost
    DB-->>API: Top-K grounded passages (within token budget)
    API->>LLM: Prompt + passages + JSON schema
    LLM-->>API: Answer + citations (coerced & validated)
    API-->>User: Streamed answer + status pill + citation chips
```

| Layer | Modules | Responsibility |
|-------|---------|----------------|
| **1. Ingest & Retrieval** | [`ingest/`](src/forgeai/ingest/__init__.py), [`retrieval/`](src/forgeai/retrieval/__init__.py) | Parses PDF (`pypdf`), CSV (row-level locators), Markdown (heading locators), and TXT; builds thread-safe SQLite FTS5 BM25 index with stopword filtering, exact SKU/ID lookup boosting, and optional dense Reciprocal Rank Fusion (`RRF`). |
| **2. Model Router & Quota** | [`llm/router.py`](src/forgeai/llm/router.py), [`groq.py`](src/forgeai/llm/groq.py), [`ollama.py`](src/forgeai/llm/ollama.py), [`quota.py`](src/forgeai/llm/quota.py) | Routes 9 logical roles from [`models.yaml`](models.yaml), enforces cross-family rules, handles Groq `json_object` coercion + `429` retry backoff, and persists daily token usage in SQLite. |
| **3. Factory & Evaluation** | [`intake.py`](src/forgeai/intake.py), [`evaluation/`](src/forgeai/evaluation/judge.py), [`optimization/`](src/forgeai/optimization/__init__.py), [`reporting.py`](src/forgeai/reporting.py) | Extracts requirements, assesses corpus groundability, synthesizes stratified eval cases (`answerable`, `refusal`, `insufficient_evidence`, `ambiguous`, `cross_document`), applies critic patches with rollback, and computes 95% Wilson intervals. |
| **4. Runtime & Web Serving** | [`runtime/agent.py`](src/forgeai/runtime/agent.py), [`runtime/tools.py`](src/forgeai/runtime/tools.py), [`server.py`](src/forgeai/server.py), [`cli.py`](src/forgeai/cli.py) | Executes bundle runtime with schema coercion, deterministic tools (`csv_lookup`, `calculator`, `current_date`, `weather`), Typer CLI, and FastAPI Web Chat UI. |

---

## The Resumable Factory Pipeline

Every `forgeai build` execution advances through checkpointed stages in [`orchestrator.py`](src/forgeai/orchestrator.py):

| Stage | Component | Output / Gate |
|-------|-----------|---------------|
| **1. Ingest** | `ingest_folder()` | Chunked `EvidenceRecord` list + SHA-256 `manifest.json` |
| **2. Intake & Groundability** | `run_intake()`, `run_groundability()` | Structured `Requirements` mapping topics to `document_supported` / `partial` / `missing` |
| **3. Agent Generation** | `generate_agent_definition()` | Validated `bundle/agent.json` with hashed system prompt & retrieval budget |
| **4. Eval Generation** | `generate_eval_cases()` | Stratified dev/holdout suite verified by an independent model family (`eval_verify`) + lexical overlap check |
| **5. Baseline Evaluation** | `judge_case()` | Deterministic gates + semantic judge (`judge` ≠ `runtime` family) + borderline repeat-judging |
| **6. Repair Loop** | `run_repair_loop()` | Critic root-cause diagnosis & prompt diff; **promotes only on `>= +2` pass gain** or critical fix with zero regression, otherwise **rolls back** |
| **7. Holdout & Controls** | `validate_controls()` | Unseen holdout split + hand-written control cases |
| **8. Scorecard & Report** | `build_scorecard()`, `generate_report()` | `scorecard.json`, `manifest.json`, and `report.md` with 95% Wilson CIs & token breakdown |

---

## Deployed Demo Assistants & Benchmarks

Two pre-built, checkpointed domain assistants are deployed live at [`https://forgeai-opdg.onrender.com`](https://forgeai-opdg.onrender.com):

| Assistant | Corpus | Runtime (`--profile groq`) | Key Metrics & Verified Capabilities |
|-----------|--------|----------------------------|-------------------------------------|
| **`hr-policy`** ([report](demos/hr-policy/run/report.md)) | `leave_policy.md`, `expense_policy.md`, `remote_work_policy.md` | `openai/gpt-oss-120b` | **Dev `64.3%`** (`9/14`), **Holdout `83.3%`** (`5/6`), **Retrieval Hit@K `100%`**; handles cross-doc leave/travel rules, probation vs parental leave tenure gates, and legal/compensation refusals |
| **`ship-spares`** ([report](demos/ship-spares/run/report.md)) | `catalogue.csv` (`SP-101`–`SP-108`), `supplier_terms.md` | `openai/gpt-oss-120b` | **Retrieval Hit@K `100%`**; exact SKU lookup (`SP-104`, `SP-105`), MOQ checks, `hazmat=true` IMDG Class 9 air-parcel blocks (`SP-107`), warranty expiry math, and non-existent SKU / Net-90 contract refusals |

> **Test Suite:** `21/21` deterministic unit tests passing (`uv run pytest -v`) covering Pydantic contracts, cross-family router validation, quota ledger enforcement, FTS5 multi-SKU & long-query retrieval, judge deterministic gates, Wilson score math, and FastAPI endpoints.

---

## Configuration & Environment Variables

### Environment (`.env`)
```bash
# Required for cloud inference (--profile groq) and Render/Docker web deployment
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### Role-Based Model Routing ([`models.yaml`](models.yaml))
Model names are never hardcoded in source code. Both profiles enforce different model families between generator/runtime and verifier/judge:

| Role | Local Profile (`ollama`) | Hosted Profile (`groq`) |
|------|--------------------------|-------------------------|
| `intake`, `groundability`, `agent_gen` | `qwen2.5:7b` | `openai/gpt-oss-20b` |
| `runtime`, `eval_gen`, `critic`, `patch` | `qwen2.5:7b` | `openai/gpt-oss-120b` |
| `eval_verify`, `judge` | `gemma3:4b` | `qwen/qwen3.8-27b` |

---

## CI/CD Pipelines

ForgeAI runs automated GitHub Actions pipelines on every push and pull request:

| Workflow | Trigger | Checks |
|----------|---------|--------|
| **[`ci.yml`](.github/workflows/ci.yml)** | Push / PR to `main` | Ruff lint check, Web Chat UI JS syntax validation (`node --check`), `21/21` pytest suite |
| **[`docker.yml`](.github/workflows/docker.yml)** | Push / PR on container/code paths | Production Docker image build + container `/health`, `/api/agents`, and UI smoke test |
| **[`security.yml`](.github/workflows/security.yml)** | Push / PR to `main` + weekly cron | Full-history secret/API-key scan, Ruff security rules (`--select S`), and CodeQL (on public repos) |

---

## Repository Index

| Path | Purpose |
|------|---------|
| **[`src/forgeai/cli.py`](src/forgeai/cli.py)** | Typer CLI entry point (`doctor`, `build`, `chat`, `eval`) |
| **[`src/forgeai/orchestrator.py`](src/forgeai/orchestrator.py)** | Resumable stage pipeline & `paused_quota` controller |
| **[`src/forgeai/server.py`](src/forgeai/server.py)** | FastAPI REST API + built-in animated Web Chat UI |
| **[`src/forgeai/contracts.py`](src/forgeai/contracts.py)** | Pydantic v2 schemas for all pipeline stages |
| **[`models.yaml`](models.yaml)** | Profile routing, model family conflict table, Groq rate limits |
| **[`prompts/`](prompts/)** | Standalone system prompts for all 8 LLM roles |
| **[`demos/`](demos/)** | `hr-policy` and `ship-spares` briefs, source docs, controls & run reports |
| **[`tests/`](tests/)** | 21 deterministic pytest specs (`contracts`, `ingest`, `retrieval`, `quota`, `router`, `judge`, `server`) |
| **[`Dockerfile`](Dockerfile)** | Lightweight Python 3.12 + `uv` production container |
| **[`render.yaml`](render.yaml)** / **[`railway.json`](railway.json)** | One-click Render Blueprint and Railway deployment configs |
