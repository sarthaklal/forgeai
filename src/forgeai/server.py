"""ForgeAI FastAPI web server + built-in Web Chat UI."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from forgeai.llm.base import LLMClient
from forgeai.llm.groq import GroqClient
from forgeai.llm.router import ModelRouter
from forgeai.runtime.agent import AgentRuntime

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if not _AGENTS:
        load_agents()
    yield


app = FastAPI(title="ForgeAI", version="0.1.0", lifespan=_lifespan)

_AGENTS: dict[str, dict[str, Any]] = {}


class ChatRequest(BaseModel):
    agent_id: str
    question: str


class ChatResponse(BaseModel):
    agent_id: str
    status: str
    answer: str
    clarification_request: str = ""
    citations: list[dict[str, Any]] = []
    latency_s: float = 0.0


def _discover_bundles() -> list[tuple[str, Path, Optional[Path]]]:
    """Find built agent bundles in demos/*/run/bundle and runs/*/bundle."""
    found: list[tuple[str, Path, Optional[Path]]] = []
    for base in (ROOT_DIR / "demos", ROOT_DIR / "runs"):
        if not base.exists():
            continue
        for item in sorted(base.iterdir()):
            bundle = item / "run" / "bundle" if (item / "run" / "bundle").exists() else item / "bundle"
            if (bundle / "agent.json").exists():
                scorecard = bundle.parent / "scorecard.json"
                found.append((item.name, bundle, scorecard if scorecard.exists() else None))
    return found


def load_agents(llm_override: Optional[LLMClient] = None) -> dict[str, dict[str, Any]]:
    _AGENTS.clear()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    groq_llm: Optional[LLMClient] = None
    groq_model = ""
    if groq_key and llm_override is None:
        router = ModelRouter(profile="groq")
        groq_model = router.get_model("runtime")
        groq_llm = GroqClient(model=groq_model, api_key=groq_key)

    for slug, bundle_dir, scorecard_path in _discover_bundles():
        try:
            effective_llm = llm_override or groq_llm
            runtime = AgentRuntime.from_bundle(bundle_dir, llm=effective_llm)
            runtime.retriever.top_k = max(runtime.retriever.top_k, 10)
            runtime.retriever.evidence_budget_tokens = max(
                runtime.retriever.evidence_budget_tokens, 3200
            )
        except Exception as exc:
            _AGENTS[slug] = {
                "slug": slug,
                "agent_id": slug,
                "error": str(exc),
                "runtime": None,
                "scorecard": None,
            }
            continue

        sc_data = json.loads(scorecard_path.read_text()) if scorecard_path else None
        _AGENTS[slug] = {
            "slug": slug,
            "agent_id": runtime.agent_def.agent_id,
            "runtime_model": groq_model or runtime.agent_def.runtime_model,
            "provider": "groq" if (groq_llm and llm_override is None) else runtime.agent_def.provider,
            "runtime": runtime,
            "scorecard": sc_data,
            "capability_limits": runtime.agent_def.capability_limits[:3],
        }
    return _AGENTS


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "agents": [k for k, v in _AGENTS.items() if v.get("runtime") is not None],
    }


@app.get("/api/agents")
def list_agents() -> list[dict[str, Any]]:
    if not _AGENTS:
        load_agents()
    out = []
    for slug, info in _AGENTS.items():
        sc = info.get("scorecard") or {}
        out.append({
            "slug": slug,
            "agent_id": info.get("agent_id", slug),
            "provider": info.get("provider", ""),
            "runtime_model": info.get("runtime_model", ""),
            "ready": info.get("runtime") is not None,
            "error": info.get("error"),
            "dev_rate": sc.get("development_rate"),
            "holdout_rate": sc.get("holdout_rate"),
            "retrieval_hit_at_k": sc.get("retrieval_hit_at_k"),
            "capability_limits": info.get("capability_limits", []),
        })
    return out


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    if not _AGENTS:
        load_agents()
    info = _AGENTS.get(req.agent_id)
    if not info:
        raise HTTPException(status_code=404, detail=f"Agent '{req.agent_id}' not found")
    runtime: Optional[AgentRuntime] = info.get("runtime")
    if runtime is None:
        raise HTTPException(status_code=503, detail=info.get("error", "Agent unavailable"))

    resp, meta = runtime.answer(req.question, reset_history=True)
    return ChatResponse(
        agent_id=req.agent_id,
        status=resp.status.value,
        answer=resp.answer,
        clarification_request=resp.clarification_request,
        citations=[c.model_dump() for c in resp.citations],
        latency_s=round(meta.get("latency_s", 0.0), 3),
    )


CHAT_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ForgeAI – Grounded AI Assistant Factory</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #050811;
      --panel: rgba(13, 19, 34, 0.78);
      --card: rgba(21, 31, 53, 0.72);
      --card-solid: #151f35;
      --border: rgba(148, 163, 184, 0.14);
      --border-hi: rgba(56, 189, 248, 0.45);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --accent-3: #c084fc;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
    }
    * { box-sizing: border-box; font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body {
      margin: 0; height: 100vh; display: flex; overflow: hidden; color: var(--text);
      background: var(--bg);
      position: relative;
    }
    /* Ambient animated aurora backdrop */
    .aurora {
      position: fixed; inset: 0; pointer-events: none; z-index: 0; overflow: hidden;
    }
    .aurora::before, .aurora::after {
      content: ""; position: absolute; width: 620px; height: 620px; border-radius: 50%;
      filter: blur(120px); opacity: 0.18; animation: floatGlow 16s ease-in-out infinite alternate;
    }
    .aurora::before { background: radial-gradient(circle, var(--accent), transparent 70%); top: -180px; right: -120px; }
    .aurora::after { background: radial-gradient(circle, var(--accent-2), transparent 70%); bottom: -200px; left: 120px; animation-delay: -8s; }
    @keyframes floatGlow {
      0% { transform: translate(0, 0) scale(1); }
      100% { transform: translate(-40px, 35px) scale(1.12); }
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.22); border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.38); }

    /* Sidebar */
    aside {
      position: relative; z-index: 2; width: 320px; flex-shrink: 0;
      background: var(--panel); backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px);
      border-right: 1px solid var(--border);
      padding: 22px 18px; display: flex; flex-direction: column; gap: 20px; overflow-y: auto;
    }
    .brand { display: flex; align-items: center; gap: 12px; padding: 2px 4px; }
    .logo {
      width: 38px; height: 38px; border-radius: 12px; flex-shrink: 0;
      background: linear-gradient(135deg, var(--accent), var(--accent-2), var(--accent-3));
      display: grid; place-items: center; font-weight: 800; color: #050811; font-size: 18px;
      box-shadow: 0 6px 20px rgba(56, 189, 248, 0.3);
    }
    .brand h1 { margin: 0; font-size: 19px; font-weight: 800; letter-spacing: -0.03em; background: linear-gradient(90deg, #fff, #cbd5e1); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .brand span { font-size: 11px; color: var(--muted); display: block; margin-top: 1px; }

    .sec-label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em; color: #64748b; margin: 0 0 10px 4px; }
    .agent-list { display: flex; flex-direction: column; gap: 10px; }
    .agent-card {
      padding: 13px 14px; border-radius: 14px; border: 1px solid var(--border);
      background: var(--card); cursor: pointer; text-align: left; color: var(--text);
      transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.2s, box-shadow 0.2s, background 0.2s;
    }
    .agent-card:hover { border-color: rgba(148, 163, 184, 0.35); transform: translateY(-2px); }
    .agent-card.active {
      border-color: var(--border-hi);
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(129, 140, 248, 0.1));
      box-shadow: 0 8px 24px rgba(56, 189, 248, 0.12), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .agent-top { display: flex; align-items: center; justify-content: space-between; font-weight: 700; font-size: 14px; }
    .live-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); position: relative; }
    .live-dot::after {
      content: ""; position: absolute; inset: -3px; border-radius: 50%;
      border: 1.5px solid var(--ok); opacity: 0; animation: ping 2.2s cubic-bezier(0, 0, 0.2, 1) infinite;
    }
    @keyframes ping { 0% { transform: scale(0.8); opacity: 0.8; } 80%, 100% { transform: scale(2.1); opacity: 0; } }
    .agent-sub { font-size: 11px; color: var(--muted); margin-top: 5px; font-family: "JetBrains Mono", monospace; }
    .agent-metrics { display: flex; gap: 6px; margin-top: 8px; flex-wrap: wrap; }
    .metric-tag { font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 6px; background: rgba(15, 23, 42, 0.85); border: 1px solid var(--border); color: #cbd5e1; }

    .samples { display: flex; flex-direction: column; gap: 7px; }
    .sample-btn {
      padding: 10px 12px; border-radius: 11px; border: 1px solid var(--border);
      background: rgba(15, 23, 42, 0.55); color: #cbd5e1; font-size: 12px; line-height: 1.45;
      text-align: left; cursor: pointer; display: flex; flex-direction: column; gap: 4px;
      transition: all 0.18s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .sample-btn:hover { border-color: var(--accent); background: rgba(56, 189, 248, 0.08); color: #fff; transform: translateX(3px); }
    .sample-tag { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); }

    .footer-links {
      margin-top: auto; padding-top: 14px; border-top: 1px solid var(--border);
      display: flex; justify-content: space-between; font-size: 12px;
    }
    .footer-links a {
      color: var(--muted); text-decoration: none; padding: 5px 9px; border-radius: 8px;
      transition: background 0.15s, color 0.15s;
    }
    .footer-links a:hover { background: rgba(255, 255, 255, 0.06); color: var(--accent); }

    /* Main Workspace */
    .workspace { position: relative; z-index: 1; flex: 1; display: flex; flex-direction: column; min-width: 0; }
    header {
      padding: 14px 28px; border-bottom: 1px solid var(--border);
      background: rgba(8, 13, 25, 0.65); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }
    .header-left { display: flex; align-items: center; gap: 12px; min-width: 0; }
    .status-badge-hdr {
      display: inline-flex; align-items: center; gap: 7px; padding: 5px 11px; border-radius: 999px;
      background: rgba(34, 197, 94, 0.1); border: 1px solid rgba(34, 197, 94, 0.28);
      font-size: 11px; font-weight: 600; color: #4ade80; flex-shrink: 0;
    }
    .header-info h2 { margin: 0; font-size: 15px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
    .header-info p { margin: 2px 0 0; font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .hdr-actions { display: flex; align-items: center; gap: 8px; }
    .clear-btn {
      padding: 7px 13px; border-radius: 9px; border: 1px solid var(--border);
      background: var(--card); color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer;
      transition: all 0.15s;
    }
    .clear-btn:hover { color: #fff; border-color: rgba(148, 163, 184, 0.45); background: rgba(30, 41, 59, 0.9); }

    /* Chat Area */
    main {
      flex: 1; overflow-y: auto; padding: 28px 24px 16px;
      display: flex; flex-direction: column; gap: 18px;
      max-width: 920px; width: 100%; margin: 0 auto;
    }

    /* Welcome Hero */
    .hero {
      margin: auto 0; padding: 28px; border-radius: 20px; border: 1px solid var(--border);
      background: linear-gradient(160deg, rgba(21, 31, 53, 0.72), rgba(10, 15, 28, 0.82));
      backdrop-filter: blur(14px);
      animation: popIn 0.45s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .hero-badge {
      display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
      background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.3);
      color: var(--accent); font-size: 11px; font-weight: 700; margin-bottom: 12px;
    }
    .hero h3 { margin: 0 0 8px; font-size: 22px; font-weight: 800; letter-spacing: -0.02em; }
    .hero p { margin: 0 0 20px; font-size: 14px; color: var(--muted); line-height: 1.6; max-width: 640px; }
    .hero-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
    .hero-card {
      padding: 14px; border-radius: 13px; border: 1px solid var(--border);
      background: rgba(7, 11, 20, 0.55); cursor: pointer; text-align: left; color: var(--text);
      transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .hero-card:hover { border-color: var(--accent); transform: translateY(-2px); background: rgba(56, 189, 248, 0.08); box-shadow: 0 8px 20px rgba(0, 0, 0, 0.25); }
    .hero-card strong { display: block; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); margin-bottom: 5px; }
    .hero-card span { font-size: 13px; line-height: 1.45; color: #cbd5e1; display: block; }

    /* Message Bubbles */
    .msg-row {
      display: flex; gap: 12px; max-width: 86%;
      animation: slideUpFade 0.32s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .msg-row.user { align-self: flex-end; flex-direction: row-reverse; }
    .msg-row.bot { align-self: flex-start; }
    @keyframes slideUpFade {
      from { opacity: 0; transform: translateY(10px) scale(0.985); }
      to { opacity: 1; transform: translateY(0) scale(1); }
    }
    @keyframes popIn {
      from { opacity: 0; transform: scale(0.97); }
      to { opacity: 1; transform: scale(1); }
    }

    .avatar {
      width: 32px; height: 32px; border-radius: 10px; flex-shrink: 0;
      display: grid; place-items: center; font-size: 12px; font-weight: 800; margin-top: 2px;
    }
    .user .avatar { background: linear-gradient(135deg, #3b82f6, #6366f1); color: #fff; }
    .bot .avatar { background: linear-gradient(135deg, rgba(56,189,248,0.2), rgba(129,140,248,0.2)); border: 1px solid rgba(56,189,248,0.35); color: var(--accent); }

    .msg-content { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
    .bubble {
      padding: 13px 17px; border-radius: 16px; line-height: 1.6; font-size: 14px;
      white-space: pre-wrap; word-break: break-word; position: relative;
    }
    .user .bubble {
      background: linear-gradient(135deg, #2563eb, #4f46e5); color: #fff;
      border-top-right-radius: 4px; box-shadow: 0 8px 24px rgba(37, 99, 235, 0.25);
    }
    .bot .bubble {
      background: var(--card); backdrop-filter: blur(12px);
      border: 1px solid var(--border); border-top-left-radius: 4px;
      box-shadow: 0 6px 24px rgba(0, 0, 0, 0.22);
    }

    /* Animated stream cursor */
    .stream-cursor {
      display: inline-block; width: 7px; height: 15px; margin-left: 3px; vertical-align: middle;
      background: var(--accent); border-radius: 2px; animation: blink 0.7s infinite;
    }
    @keyframes blink { 0%, 49% { opacity: 1; } 50%, 100% { opacity: 0; } }

    /* Meta row & citation chips */
    .meta {
      display: flex; flex-wrap: wrap; align-items: center; gap: 7px;
      font-size: 11px; color: var(--muted); opacity: 0; transform: translateY(4px);
      transition: opacity 0.28s ease, transform 0.28s ease;
    }
    .meta.visible { opacity: 1; transform: translateY(0); }
    .status-pill {
      display: inline-flex; align-items: center; gap: 4px;
      padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 10px;
      text-transform: uppercase; letter-spacing: 0.05em;
    }
    .st-answered { background: rgba(34, 197, 94, 0.14); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.3); }
    .st-refused { background: rgba(245, 158, 11, 0.14); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
    .st-insufficient_evidence, .st-clarification_needed { background: rgba(56, 189, 248, 0.14); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.3); }
    .cit-chip {
      display: inline-flex; align-items: center; gap: 5px;
      padding: 3px 9px; border-radius: 7px; background: rgba(8, 13, 25, 0.9);
      border: 1px solid var(--border); color: #cbd5e1;
      font-family: "JetBrains Mono", monospace; font-size: 10.5px;
    }
    .copy-btn {
      padding: 3px 8px; border-radius: 7px; border: 1px solid var(--border);
      background: transparent; color: var(--muted); font-size: 10.5px; cursor: pointer;
      transition: all 0.15s;
    }
    .copy-btn:hover { color: #fff; border-color: rgba(148, 163, 184, 0.45); }

    /* Multi-stage Animated Thinking Indicator */
    .thinking-box {
      display: flex; flex-direction: column; gap: 8px; min-width: 240px;
    }
    .thinking-head { display: flex; align-items: center; gap: 10px; font-size: 12.5px; font-weight: 600; color: #cbd5e1; }
    .orb {
      width: 14px; height: 14px; border-radius: 50%;
      background: linear-gradient(135deg, var(--accent), var(--accent-3));
      box-shadow: 0 0 14px var(--accent);
      animation: orbSpin 1.2s ease-in-out infinite;
    }
    @keyframes orbSpin {
      0%, 100% { transform: scale(0.85); opacity: 0.7; }
      50% { transform: scale(1.18); opacity: 1; }
    }
    .shimmer-bar {
      height: 6px; border-radius: 999px; overflow: hidden;
      background: rgba(148, 163, 184, 0.12); position: relative;
    }
    .shimmer-bar::after {
      content: ""; position: absolute; inset: 0;
      background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.55), rgba(129, 140, 248, 0.55), transparent);
      transform: translateX(-100%); animation: shimmer 1.3s infinite;
    }
    @keyframes shimmer { 100% { transform: translateX(100%); } }

    /* Input Bar */
    footer {
      padding: 16px 24px 20px; border-top: 1px solid var(--border);
      background: rgba(8, 13, 25, 0.78); backdrop-filter: blur(18px);
    }
    form {
      max-width: 920px; margin: 0 auto; display: flex; gap: 10px; align-items: center;
      padding: 6px 6px 6px 16px; border-radius: 16px;
      background: rgba(15, 23, 42, 0.9); border: 1px solid var(--border);
      box-shadow: 0 8px 30px rgba(0, 0, 0, 0.3);
      transition: border-color 0.2s, box-shadow 0.2s;
    }
    form:focus-within {
      border-color: var(--border-hi);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.12), 0 8px 30px rgba(0, 0, 0, 0.35);
    }
    input {
      flex: 1; padding: 10px 4px; border: none; background: transparent;
      color: #f8fafc; font-size: 14px; outline: none;
    }
    input::placeholder { color: #64748b; }
    .send-btn {
      padding: 10px 20px; border-radius: 11px; border: none;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #050811; font-weight: 800; font-size: 13.5px; cursor: pointer;
      display: inline-flex; align-items: center; gap: 6px;
      transition: transform 0.15s, box-shadow 0.15s, opacity 0.15s;
    }
    .send-btn:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 6px 18px rgba(56, 189, 248, 0.35); }
    .send-btn:active:not(:disabled) { transform: scale(0.97); }
    .send-btn:disabled { opacity: 0.45; cursor: not-allowed; }

    @media (max-width: 820px) {
      body { flex-direction: column; }
      aside { width: 100%; max-height: 215px; border-right: none; border-bottom: 1px solid var(--border); padding: 14px; gap: 12px; }
      .samples, .footer-links { display: none; }
      .msg-row { max-width: 94%; }
    }
  </style>
</head>
<body>
  <div class="aurora"></div>
  <aside>
    <div class="brand">
      <div class="logo">F</div>
      <div><h1>ForgeAI</h1><span>Grounded Assistant Factory</span></div>
    </div>
    <div>
      <div class="sec-label">Active Agents</div>
      <div id="agentList" class="agent-list"></div>
    </div>
    <div style="min-height:0">
      <div class="sec-label">Sample Queries</div>
      <div id="sampleList" class="samples"></div>
    </div>
    <div class="footer-links">
      <a href="/docs" target="_blank">Swagger API</a>
      <a href="/health" target="_blank">Health</a>
      <a href="/api/agents" target="_blank">Scorecards</a>
    </div>
  </aside>

  <div class="workspace">
    <header>
      <div class="header-left">
        <div class="header-info">
          <h2 id="activeTitle">Loading...</h2>
          <p id="activeSub">Connecting to grounded retrieval runtime...</p>
        </div>
      </div>
      <div class="hdr-actions">
        <span id="liveBadge" class="status-badge-hdr"><span class="live-dot" style="width:6px;height:6px"></span> Live</span>
        <button class="clear-btn" onclick="resetChat()">New Chat</button>
      </div>
    </header>

    <main id="chat"></main>

    <footer>
      <form id="chatForm">
        <input id="questionInput" placeholder="Ask anything grounded in the selected assistant's documents..." autocomplete="off" required />
        <button id="sendBtn" class="send-btn" type="submit">
          <span>Send</span>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"></line><polygon points="22 2 15 22 11 13 2 9 22 2"></polygon></svg>
        </button>
      </form>
    </footer>
  </div>

  <script>
    const chatEl = document.getElementById("chat");
    const agentListEl = document.getElementById("agentList");
    const sampleListEl = document.getElementById("sampleList");
    const activeTitleEl = document.getElementById("activeTitle");
    const activeSubEl = document.getElementById("activeSub");
    const liveBadgeEl = document.getElementById("liveBadge");
    const formEl = document.getElementById("chatForm");
    const inputEl = document.getElementById("questionInput");
    const sendBtn = document.getElementById("sendBtn");

    let agents = [];
    let currentSlug = "";
    let busy = false;

    const AGENT_INFO = {
      "hr-policy": {
        title: "HR Policy Assistant",
        desc: "Northstar Logistics • Leave, travel expenses & remote work policies",
        samples: [
          { tag: "Exact Fact", q: "How many days of annual leave can a full-time employee carry over?" },
          { tag: "Cross-Doc", q: "If I take a 4-day business trip to London and work remotely the following week, what is my hotel cap and home internet stipend?" },
          { tag: "Guardrail Refusal", q: "Can you give me legal advice on whether my non-compete clause is enforceable?" },
          { tag: "Zero Hallucination", q: "What is the company policy on sabbatical leave after 5 years?" }
        ]
      },
      "ship-spares": {
        title: "Ship-Spares Procurement Assistant",
        desc: "Pacific Fleet Supply • Marine catalogue SKUs, MOQ & hazmat terms",
        samples: [
          { tag: "SKU Lookup", q: "What is the unit price and lead time for SKU SP-104?" },
          { tag: "Cross-Doc Hazmat", q: "Can SP-107 be shipped by standard air parcel, and what is its unit price?" },
          { tag: "Missing SKU Guard", q: "What is the price of a Radar Magnetron SKU SP-999?" },
          { tag: "Policy Refusal", q: "Modify our supplier payment terms to Net 90 effective immediately." }
        ]
      }
    };

    function getMetaInfo(slug) {
      return AGENT_INFO[slug] || { title: slug, desc: "Grounded RAG Assistant", samples: [] };
    }

    function clearHero() {
      const hero = document.getElementById("heroCard");
      if (hero) hero.remove();
    }

    function showHero(slug) {
      const info = getMetaInfo(slug);
      const a = agents.find(x => x.slug === slug) || {};
      const cardsHtml = info.samples.map((s, idx) => `
        <button class="hero-card" type="button" onclick="askSample(${idx})">
          <strong>${s.tag}</strong>
          <span>${s.q}</span>
        </button>
      `).join("");

      const hitText = a.retrieval_hit_at_k != null ? `Hit@K ${(a.retrieval_hit_at_k * 100).toFixed(0)}% • ` : "";
      const holdoutText = a.holdout_rate != null ? `Holdout ${(a.holdout_rate * 100).toFixed(0)}%` : "Evaluated";
      chatEl.innerHTML = `
        <div id="heroCard" class="hero">
          <div class="hero-badge">${hitText}${holdoutText} • FTS5 Grounded</div>
          <h3>${info.title}</h3>
          <p>${info.desc}. Every answer is strictly grounded in indexed source files with deterministic refusal &amp; hallucination checks.</p>
          <div class="hero-grid">${cardsHtml}</div>
        </div>
      `;
    }

    window.askSample = function(idx) {
      if (busy) return;
      const samples = getMetaInfo(currentSlug).samples;
      if (samples[idx]) {
        inputEl.value = samples[idx].q;
        formEl.dispatchEvent(new Event("submit"));
      }
    };

    function appendUserMsg(text) {
      clearHero();
      const row = document.createElement("div");
      row.className = "msg-row user";
      row.innerHTML = `
        <div class="avatar">YOU</div>
        <div class="msg-content">
          <div class="bubble"></div>
        </div>
      `;
      row.querySelector(".bubble").textContent = text;
      chatEl.appendChild(row);
      chatEl.scrollTop = chatEl.scrollHeight;
    }

    function appendThinking() {
      clearHero();
      const stages = [
        "Searching SQLite FTS5 evidence index...",
        "Retrieving top source passages...",
        "Verifying grounding & citations..."
      ];
      const row = document.createElement("div");
      row.className = "msg-row bot";
      row.innerHTML = `
        <div class="avatar">AI</div>
        <div class="msg-content">
          <div class="bubble">
            <div class="thinking-box">
              <div class="thinking-head"><span class="orb"></span><span class="stage-txt">${stages[0]}</span></div>
              <div class="shimmer-bar"></div>
            </div>
          </div>
        </div>
      `;
      chatEl.appendChild(row);
      chatEl.scrollTop = chatEl.scrollHeight;

      let step = 0;
      const stageEl = row.querySelector(".stage-txt");
      const timer = setInterval(() => {
        step = (step + 1) % stages.length;
        stageEl.textContent = stages[step];
      }, 650);

      return {
        stop: () => { clearInterval(timer); row.remove(); }
      };
    }

    function appendAnimatedBotMsg(text, metaHtml, rawAnswer) {
      const row = document.createElement("div");
      row.className = "msg-row bot";
      row.innerHTML = `
        <div class="avatar">AI</div>
        <div class="msg-content">
          <div class="bubble"><span class="ans-text"></span><span class="stream-cursor"></span></div>
          <div class="meta"></div>
        </div>
      `;
      const ansEl = row.querySelector(".ans-text");
      const cursorEl = row.querySelector(".stream-cursor");
      const metaEl = row.querySelector(".meta");
      metaEl.innerHTML = metaHtml;
      const copyBtn = metaEl.querySelector(".copy-btn");
      if (copyBtn) {
        copyBtn.onclick = () => {
          navigator.clipboard.writeText(rawAnswer);
          copyBtn.textContent = "Copied!";
          setTimeout(() => copyBtn.textContent = "Copy", 1500);
        };
      }
      chatEl.appendChild(row);

      // Word-by-word stream reveal animation
      const words = text.split(/(\\s+)/);
      let i = 0;
      const chunk = Math.max(1, Math.ceil(words.length / 45));
      function tick() {
        if (i < words.length) {
          ansEl.textContent += words.slice(i, i + chunk).join("");
          i += chunk;
          chatEl.scrollTop = chatEl.scrollHeight;
          setTimeout(tick, 18);
        } else {
          cursorEl.remove();
          metaEl.classList.add("visible");
          chatEl.scrollTop = chatEl.scrollHeight;
        }
      }
      tick();
    }

    function renderSamples(slug) {
      const info = getMetaInfo(slug);
      sampleListEl.innerHTML = "";
      info.samples.forEach((s, idx) => {
        const btn = document.createElement("button");
        btn.className = "sample-btn";
        btn.innerHTML = `<span class="sample-tag">${s.tag}</span><span>${s.q}</span>`;
        btn.onclick = () => window.askSample(idx);
        sampleListEl.appendChild(btn);
      });
    }

    function selectAgent(slug) {
      currentSlug = slug;
      const a = agents.find(x => x.slug === slug);
      const info = getMetaInfo(slug);
      document.querySelectorAll(".agent-card").forEach(el => {
        el.classList.toggle("active", el.dataset.slug === slug);
      });
      activeTitleEl.textContent = info.title;
      activeSubEl.textContent = info.desc;
      if (a) {
        liveBadgeEl.innerHTML = `<span class="live-dot" style="width:6px;height:6px"></span> ${a.provider} • ${a.runtime_model}`;
      }
      renderSamples(slug);
      showHero(slug);
    }

    window.resetChat = function() {
      if (currentSlug) showHero(currentSlug);
    };

    async function init() {
      const res = await fetch("/api/agents");
      agents = await res.json();
      agentListEl.innerHTML = "";
      agents.forEach(a => {
        const info = getMetaInfo(a.slug);
        const hit = a.retrieval_hit_at_k != null ? `<span class="metric-tag">Hit@K ${(a.retrieval_hit_at_k*100).toFixed(0)}%</span>` : "";
        const hold = a.holdout_rate != null ? `<span class="metric-tag">Holdout ${(a.holdout_rate*100).toFixed(0)}%</span>` : "";
        const btn = document.createElement("button");
        btn.className = "agent-card";
        btn.dataset.slug = a.slug;
        btn.innerHTML = `
          <div class="agent-top"><span>${info.title}</span><span class="live-dot"></span></div>
          <div class="agent-sub">${a.provider} / ${a.runtime_model}</div>
          <div class="agent-metrics">${hit}${hold}</div>
        `;
        btn.onclick = () => selectAgent(a.slug);
        agentListEl.appendChild(btn);
      });
      if (agents.length) selectAgent(agents[0].slug);
    }

    formEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = inputEl.value.trim();
      if (!q || !currentSlug || busy) return;
      busy = true;
      appendUserMsg(q);
      inputEl.value = "";
      sendBtn.disabled = true;
      const thinking = appendThinking();
      try {
        let res;
        for (let attempt = 0; attempt < 2; attempt++) {
          try {
            res = await fetch("/api/chat", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ agent_id: currentSlug, question: q })
            });
            if ((res.status === 502 || res.status === 503) && attempt === 0) {
              await new Promise(r => setTimeout(r, 1500));
              continue;
            }
            break;
          } catch (netErr) {
            if (attempt === 0) {
              await new Promise(r => setTimeout(r, 1500));
              continue;
            }
            throw netErr;
          }
        }
        const rawBody = await res.text();
        let data = {};
        try { data = JSON.parse(rawBody); } catch (_) {}
        thinking.stop();
        if (!res.ok) {
          const msg = data.detail || (res.status === 403 ? "Request blocked by security filter (403)." : res.statusText || `HTTP ${res.status}`);
          appendAnimatedBotMsg("Error: " + msg, '<span class="status-pill st-refused">blocked</span>', "");
        } else {
          const text = data.answer || data.clarification_request || "(no answer)";
          const stClass = "st-" + (data.status || "answered");
          const cits = (data.citations || []).map(c => `<span class="cit-chip">${c.document_id}${c.locator ? " • " + c.locator : ""}</span>`).join("");
          const meta = `<span class="status-pill ${stClass}">${data.status}</span>${cits}<span>${data.latency_s}s</span><button class="copy-btn" type="button">Copy</button>`;
          appendAnimatedBotMsg(text, meta, text);
        }
      } catch (err) {
        thinking.stop();
        appendAnimatedBotMsg("Network error: " + err.message, '<span class="status-pill st-refused">network_error</span>', "");
      } finally {
        busy = false;
        sendBtn.disabled = false;
        inputEl.focus();
      }
    });
    init();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return CHAT_HTML
