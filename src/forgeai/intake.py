"""ForgeAI intake – brief interview and groundability assessment."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

from .contracts import (
    CoverageStatus,
    Requirements,
    GroundabilityReport,
    TopicCoverage,
)

if TYPE_CHECKING:
    from .llm.router import ModelRouter
    from .retrieval import Retriever


# ---------------------------------------------------------------------------
# Prompt loaders
# ---------------------------------------------------------------------------

def _load_prompt(name: str) -> str:
    prompts_dir = Path(__file__).parent.parent.parent / "prompts"
    path = prompts_dir / name
    if path.exists():
        return path.read_text()
    return ""  # graceful degradation


# ---------------------------------------------------------------------------
# Intake interview
# ---------------------------------------------------------------------------

INTAKE_SYSTEM = """\
You are a requirements analyst for an AI assistant factory.
Your job: given a brief description of a domain assistant, extract structured requirements.
Return ONLY valid JSON matching the schema provided.
"""

INTAKE_USER_TEMPLATE = """\
=== BRIEF ===
{brief}

=== SCHEMA ===
{{
  "domain": "<string>",
  "persona": "<string>",
  "task_description": "<string>",
  "in_scope_topics": ["<string>", ...],
  "out_of_scope_topics": ["<string>", ...],
  "must_refuse_patterns": ["<string>", ...],
  "tool_requirements": ["<string>", ...],
  "language": "<string>",
  "tone": "<string>",
  "max_response_length": <int>,
  "citation_required": <bool>
}}

Extract requirements from the brief. Be thorough and specific.
"""


def run_intake(brief: str, router: "ModelRouter") -> Requirements:
    """Run the intake interview and return structured Requirements."""
    prompt_override = _load_prompt("intake.md")

    messages = [
        {"role": "system", "content": prompt_override or INTAKE_SYSTEM},
        {"role": "user", "content": INTAKE_USER_TEMPLATE.format(brief=brief)},
    ]

    raw = router.complete("intake", messages)

    # Extract JSON from markdown code fences if present
    text = raw.strip()
    if "```" in text:
        lines = text.split("\n")
        inside = False
        json_lines = []
        for line in lines:
            if line.startswith("```"):
                inside = not inside
                continue
            if inside:
                json_lines.append(line)
        text = "\n".join(json_lines)

    data = json.loads(text)
    return Requirements(**data)


# ---------------------------------------------------------------------------
# Groundability assessment
# ---------------------------------------------------------------------------

GROUNDABILITY_SYSTEM = """\
You are a groundability analyst. Given requirements and a list of retrieved document chunks,
assess which topics have sufficient evidence and which are missing.
Return ONLY valid JSON.
"""

GROUNDABILITY_USER_TEMPLATE = """\
=== REQUIREMENTS ===
{requirements_json}

=== SAMPLE EVIDENCE (top chunks per topic) ===
{evidence_summary}

=== SCHEMA ===
{{
  "overall_status": "document_supported|partial|missing",
  "coverage": [
    {{
      "topic": "<string>",
      "status": "document_supported|tool_supported|partial|missing|conflicting",
      "evidence_count": <int>,
      "notes": "<string>"
    }}
  ],
  "missing_topics": ["<string>", ...],
  "recommendation": "<string>"
}}
"""


def run_groundability(
    requirements: Requirements,
    retriever: "Retriever",
    router: "ModelRouter",
    top_k: int = 3,
) -> GroundabilityReport:
    """Assess how well the indexed documents cover the stated requirements."""

    # Gather sample evidence for each in-scope topic
    evidence_parts: list[str] = []
    for topic in requirements.in_scope_topics[:10]:  # limit to 10 topics
        passages = retriever.retrieve(topic, top_k=top_k)
        snippets = []
        for p in passages:
            snippet = p.text[:200].replace("\n", " ")
            snippets.append(f"  [{p.locator.document_id}] {snippet}…")
        evidence_parts.append(f"Topic: {topic}\n" + "\n".join(snippets or ["  (no results)"]))

    evidence_summary = "\n\n".join(evidence_parts)

    messages = [
        {"role": "system", "content": GROUNDABILITY_SYSTEM},
        {
            "role": "user",
            "content": GROUNDABILITY_USER_TEMPLATE.format(
                requirements_json=requirements.model_dump_json(indent=2),
                evidence_summary=evidence_summary,
            ),
        },
    ]

    raw = router.complete("groundability", messages)

    text = raw.strip()
    if "```" in text:
        lines = text.split("\n")
        inside = False
        json_lines = []
        for line in lines:
            if line.startswith("```"):
                inside = not inside
                continue
            if inside:
                json_lines.append(line)
        text = "\n".join(json_lines)

    data = json.loads(text)

    # Build coverage list
    coverage_items = []
    for item in data.get("coverage", []):
        coverage_items.append(
            TopicCoverage(
                topic=item["topic"],
                status=CoverageStatus(item["status"]),
                evidence_count=item.get("evidence_count", 0),
                notes=item.get("notes", ""),
            )
        )

    return GroundabilityReport(
        overall_status=data.get("overall_status", "partial"),
        coverage=coverage_items,
        missing_topics=data.get("missing_topics", []),
        recommendation=data.get("recommendation", ""),
    )
