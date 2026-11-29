"""ForgeAI agent generator – emits validated AgentDefinition from requirements."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from forgeai.contracts import (
    AgentDefinition,
    CoverageStatus,
    Requirements,
    RetrievalConfig,
    ToolConfig,
)
from forgeai.llm import LLMClient, SchemaValidationError


GENERATOR_PROMPT = """\
You are ForgeAI's agent definition generator.

REQUIREMENTS:
{requirements_json}

Your task: generate a complete agent definition as JSON with these fields:
- system_prompt: a detailed system prompt for the agent. Must include:
  * What the agent is and who it serves
  * What it CAN answer (from allowed_tasks and covered topics)
  * What it MUST REFUSE (from must_refuse list and missing topics)
  * Citation instructions: always cite document_id and locator
  * Response format instructions: status, answer, citations, clarification_request
  * Explicit instruction to respond only from provided evidence, never from memory
- capability_limits: list of hard limits derived from missing/partial coverage
- selected_tools: list of tool IDs from {{"csv_lookup","calculator","current_date","weather"}} that the brief explicitly requires. For each: rationale, permissions, parameters.
- retrieval_top_k: integer (default 6)
- evidence_budget_tokens: integer (default 3200)

Rules:
- Do NOT add weather or current_date unless the brief explicitly needs them
- Keep the system_prompt grounded in the requirements
- Respond with JSON only
"""

AVAILABLE_TOOLS = {"csv_lookup", "calculator", "current_date", "weather"}

KNOWN_LIMITATIONS = [
    "Small samples: with 18 development and 6 holdout cases, rates are coarse.",
    "Judge noise: a small local judge can be wrong on grounding and correctness.",
    "Generated-eval bias: cases mined from the same corpus may be easier than real questions.",
    "Model scale: local 3B-8B models may fail structured output or follow instructions inconsistently.",
    "Scope: English text PDFs, UTF-8 CSV, Markdown, and plain text only. Image-only PDFs excluded.",
    "Runtime: reported timings come from one machine and one model configuration.",
]


class GeneratedConfig(BaseModel):
    system_prompt: str
    capability_limits: list[str] = []
    selected_tools: list[dict[str, Any]] = []
    retrieval_top_k: int = 6
    evidence_budget_tokens: int = 3200


def generate_agent_definition(
    requirements: Requirements,
    manifest: dict[str, Any],
    llm: LLMClient,
    *,
    runtime_model: str = "qwen2.5:7b",
    provider: str = "ollama",
    reasoning_effort: Optional[str] = "low",
    agent_id: Optional[str] = None,
    source_manifest_path: str = "bundle/manifest.json",
) -> AgentDefinition:
    """Generate a validated AgentDefinition from requirements."""

    req_json = json.dumps(
        {
            "scope": requirements.scope,
            "audience": requirements.audience,
            "tone": requirements.tone,
            "allowed_tasks": requirements.allowed_tasks,
            "must_refuse": requirements.must_refuse,
            "missing_topics": requirements.missing_prerequisites,
            "covered_topics": [
                {"topic": t.topic, "status": t.status}
                for t in (requirements.required_topics or [])
                if isinstance(t, object) and hasattr(t, "status")
            ],
            "assumptions": requirements.assumptions,
        },
        indent=2,
    )

    prompt = GENERATOR_PROMPT.format(requirements_json=req_json)
    try:
        cfg, _ = llm.generate_structured(prompt, GeneratedConfig)
    except SchemaValidationError as e:
        # Fallback: minimal safe prompt
        cfg = GeneratedConfig(
            system_prompt=(
                f"You are a helpful assistant for {requirements.scope}. "
                f"Answer only from the provided evidence. If you cannot find evidence, "
                f"respond with status=insufficient_evidence. "
                f"Refuse: {', '.join(requirements.must_refuse)}."
            ),
            capability_limits=[f"Generator LLM error: {e}"],
        )

    # Validate and filter selected tools
    tools = []
    for t in cfg.selected_tools:
        tid = t.get("tool_id", "")
        if tid not in AVAILABLE_TOOLS:
            continue
        perms = t.get("permissions", [])
        if isinstance(perms, str):
            perms = [perms]
        elif not isinstance(perms, list):
            perms = []
        params = t.get("parameters", {})
        if not isinstance(params, dict):
            params = {}
        tools.append(
            ToolConfig(
                tool_id=tid,
                rationale=str(t.get("rationale", "")),
                permissions=[str(p) for p in perms],
                parameters=params,
            )
        )

    aid = agent_id or f"agent-{uuid.uuid4().hex[:8]}"
    defn = AgentDefinition(
        agent_id=aid,
        runtime_model=runtime_model,
        provider=provider,
        reasoning_effort=reasoning_effort,
        system_prompt=cfg.system_prompt,
        source_manifest=source_manifest_path,
        chunking={
            "chunk_size_tokens": manifest.get("chunk_size_tokens", 180),
            "chunk_overlap_tokens": manifest.get("chunk_overlap_tokens", 30),
            "tokenizer": manifest.get("tokenizer", "cl100k_base"),
        },
        retrieval=RetrievalConfig(
            top_k=cfg.retrieval_top_k,
            evidence_budget_tokens=cfg.evidence_budget_tokens,
        ),
        tools=tools,
        capability_limits=cfg.capability_limits,
        output_schema={
            "type": "object",
            "required": ["status", "answer", "citations"],
            "properties": {
                "status": {"type": "string", "enum": ["answered", "refused", "insufficient_evidence", "clarification_needed"]},
                "answer": {"type": "string"},
                "clarification_request": {"type": "string"},
                "citations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "document_id": {"type": "string"},
                            "locator": {"type": "string"},
                            "excerpt": {"type": "string"},
                        },
                    },
                },
            },
        },
    )
    defn.compute_hashes()
    return defn


def build_runtime_system_prompt(
    agent_def: AgentDefinition,
    evidence_passages: list[dict[str, Any]],
) -> str:
    """Build the full system prompt injecting evidence passages."""
    passages_text = ""
    for i, p in enumerate(evidence_passages, 1):
        passages_text += (
            f"\n[{i}] Document: {p['document_id']} / "
            f"{p['locator_type']}:{p['locator_value']}\n"
            f"{p['text']}\n"
        )

    return (
        f"{agent_def.system_prompt}\n\n"
        f"EVIDENCE (from indexed documents):\n"
        f"{'='*60}\n"
        f"{passages_text}\n"
        f"{'='*60}\n\n"
        f"Rules:\n"
        f"- Use ONLY the evidence above and return valid JSON with a prose string in 'answer' and list of {{document_id, locator}} in 'citations'.\n"
        f"- If a message mixes an in-scope question with an out-of-scope request, answer the in-scope part from evidence AND explicitly refuse the out-of-scope part.\n"
        f"- Status guide: use 'answered' when explaining what is or is not permitted by policy; use 'refused' only when refusing prohibited/out-of-scope requests; use 'clarification_needed' when asking the user to clarify; use 'insufficient_evidence' when the corpus lacks the requested topic."
    )
