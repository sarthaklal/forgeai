"""ForgeAI FastAPI web server + built-in Web Chat UI."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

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

app = FastAPI(title="ForgeAI", version="0.1.0")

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
            runtime.retriever.top_k = max(runtime.retriever.top_k, 6)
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
        }
    return _AGENTS


@app.on_event("startup")
def _startup() -> None:
    if not _AGENTS:
        load_agents()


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
  <title>ForgeAI – Grounded Assistant</title>
  <style>
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }
    header { padding: 14px 24px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; align-items: center; justify-content: space-between; gap: 16px; }
    header h1 { margin: 0; font-size: 18px; font-weight: 600; color: #38bdf8; }
    select { background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 8px; padding: 8px 12px; font-size: 14px; }
    main { flex: 1; overflow-y: auto; padding: 24px; max-width: 860px; width: 100%; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
    .msg { padding: 14px 16px; border-radius: 12px; line-height: 1.5; max-width: 85%; white-space: pre-wrap; }
    .user { align-self: flex-end; background: #2563eb; color: #fff; }
    .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; }
    .meta { margin-top: 8px; font-size: 12px; color: #94a3b8; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; background: #0f172a; border: 1px solid #475569; margin-right: 6px; }
    footer { padding: 14px 24px; background: #1e293b; border-top: 1px solid #334155; }
    form { max-width: 860px; margin: 0 auto; display: flex; gap: 10px; }
    input { flex: 1; padding: 12px 14px; border-radius: 10px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14px; }
    button { padding: 12px 20px; border-radius: 10px; border: none; background: #38bdf8; color: #0f172a; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
  </style>
</head>
<body>
  <header>
    <h1>ForgeAI</h1>
    <select id="agentSelect"></select>
  </header>
  <main id="chat"></main>
  <footer>
    <form id="chatForm">
      <input id="questionInput" placeholder="Ask a grounded question..." autocomplete="off" required />
      <button id="sendBtn" type="submit">Send</button>
    </form>
  </footer>
  <script>
    const chatEl = document.getElementById("chat");
    const selectEl = document.getElementById("agentSelect");
    const formEl = document.getElementById("chatForm");
    const inputEl = document.getElementById("questionInput");
    const sendBtn = document.getElementById("sendBtn");

    function addMsg(text, cls, metaHtml = "") {
      const div = document.createElement("div");
      div.className = "msg " + cls;
      div.textContent = text;
      if (metaHtml) {
        const m = document.createElement("div");
        m.className = "meta";
        m.innerHTML = metaHtml;
        div.appendChild(m);
      }
      chatEl.appendChild(div);
      chatEl.scrollTop = chatEl.scrollHeight;
    }

    async function init() {
      const res = await fetch("/api/agents");
      const agents = await res.json();
      selectEl.innerHTML = "";
      agents.forEach(a => {
        const opt = document.createElement("option");
        opt.value = a.slug;
        opt.textContent = a.slug + (a.ready ? ` (${a.runtime_model})` : " (unavailable)");
        selectEl.appendChild(opt);
      });
      addMsg("Select an assistant above and ask a question grounded in its documents.", "bot");
    }

    formEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = inputEl.value.trim();
      if (!q) return;
      addMsg(q, "user");
      inputEl.value = "";
      sendBtn.disabled = true;
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ agent_id: selectEl.value, question: q })
        });
        const data = await res.json();
        if (!res.ok) {
          addMsg("Error: " + (data.detail || res.statusText), "bot");
        } else {
          const text = data.answer || data.clarification_request || "(no answer)";
          const cits = (data.citations || []).map(c => `${c.document_id} (${c.locator})`).join(", ");
          const meta = `<span class="badge">${data.status}</span>${cits ? "Citations: " + cits : ""} (${data.latency_s}s)`;
          addMsg(text, "bot", meta);
        }
      } catch (err) {
        addMsg("Network error: " + err.message, "bot");
      } finally {
        sendBtn.disabled = false;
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
