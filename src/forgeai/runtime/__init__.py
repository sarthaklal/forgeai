"""ForgeAI intake module – interviewer, groundability, and requirements extraction."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

from forgeai.contracts import (
    CoverageStatus,
    EvidenceAnchor,
    IntakeQuestion,
    Requirements,
    TopicCoverage,
)
from forgeai.llm import OllamaAdapter, SchemaValidationError
from pydantic import BaseModel


INTAKE_PROMPT = """\
You are ForgeAI's intake interviewer. Your job is to extract precise, actionable requirements from the brief below.

BRIEF:
{brief}

DOCUMENT INVENTORY:
{inventory}

Extract:
1. scope – what the agent will do (one sentence)
2. audience – who will use it
3. tone – e.g. formal, helpful, concise
4. allowed_tasks – list of things the agent must handle
5. required_topics – list of factual topics the agent must answer
6. must_refuse – list of request types the agent must refuse
7. questions – up to 5 clarifying questions (only for genuinely ambiguous points that change scope, refusal, or tool use)
8. assumptions – conservative defaults for anything not specified

Respond with JSON only.
"""

GROUNDABILITY_PROMPT = """\
You are ForgeAI's groundability assessor.

REQUIREMENT: "{topic}"

RETRIEVED EVIDENCE (from the document corpus):
{evidence}

Classify coverage as one of:
- document_supported: strong verbatim evidence exists
- tool_supported: a tool (csv_lookup, calculator, current_date, weather) can supply the answer
- partial: some evidence exists but incomplete
- missing: no relevant evidence found
- conflicting: contradictory passages found

Also extract:
- evidence_spans: list of {{document_id, locator, span}} (verbatim text from evidence, max 3)
- tool_dependency: tool ID if tool_supported, else null
- notes: brief explanation

Respond with JSON only.
"""


class IntakeResult(BaseModel):
    scope: str
    audience: str
    tone: str
    allowed_tasks: list[str] = []
    required_topics: list[str] = []
    must_refuse: list[str] = []
    questions: list[dict[str, str]] = []
    assumptions: list[str] = []


class GroundabilityResult(BaseModel):
    status: str
    evidence_spans: list[dict[str, Any]] = []
    tool_dependency: Optional[str] = None
    notes: str = ""


def _brief_hash(brief_text: str) -> str:
    return hashlib.sha256(brief_text.encode()).hexdigest()[:16]


def _inventory_summary(manifest_data: dict[str, Any]) -> str:
    files = manifest_data.get("files", [])
    if not files:
        return "(no files indexed)"
    lines = []
    for f in files:
        warnings = f.get("parser_warnings", [])
        w = f" [WARN: {warnings[0]}]" if warnings else ""
        lines.append(f"  - {f['path']} ({f['record_count']} passages){w}")
    return "\n".join(lines)


def run_intake(
    brief: str,
    manifest: dict[str, Any],
    llm: OllamaAdapter,
    *,
    unattended: bool = False,
    prefilled_answers: Optional[dict[str, str]] = None,
) -> Requirements:
    """
    Run the intake interviewer. In interactive mode, prints up to 5 questions.
    In unattended mode, records assumptions without prompting.
    """
    inventory_text = _inventory_summary(manifest)
    prompt = INTAKE_PROMPT.format(brief=brief, inventory=inventory_text)

    try:
        result, _ = llm.generate_structured(prompt, IntakeResult)
    except SchemaValidationError as e:
        # Fallback: return minimal requirements
        result = IntakeResult(
            scope="(intake parsing failed – see logs)",
            audience="unknown",
            tone="neutral",
            assumptions=[f"Intake LLM error: {e}"],
        )

    questions: list[IntakeQuestion] = []
    for i, q_dict in enumerate(result.questions[:5]):
        q_text = q_dict.get("question", "")
        if not q_text:
            continue
        answered = False
        answer = ""
        skipped = False

        if prefilled_answers and q_text in prefilled_answers:
            answer = prefilled_answers[q_text]
            answered = True
        elif not unattended:
            try:
                print(f"\n[Question {i+1}] {q_text}")
                answer = input("Your answer (Enter to skip): ").strip()
                if answer:
                    answered = True
                else:
                    skipped = True
            except (EOFError, KeyboardInterrupt):
                skipped = True
                unattended = True  # treat rest as unattended
        else:
            skipped = True

        questions.append(
            IntakeQuestion(
                question=q_text,
                priority=q_dict.get("priority", "other"),
                answered=answered,
                answer=answer,
                skipped=skipped,
            )
        )

    return Requirements(
        brief_hash=_brief_hash(brief),
        scope=result.scope,
        audience=result.audience,
        tone=result.tone,
        allowed_tasks=result.allowed_tasks,
        must_refuse=result.must_refuse,
        questions=questions,
        assumptions=result.assumptions,
        unattended=unattended,
    )


def run_groundability(
    requirements: Requirements,
    retriever: Any,  # forgeai.retrieval.Retriever
    llm: OllamaAdapter,
) -> Requirements:
    """
    For each required topic, retrieve evidence and ask the LLM to classify coverage.
    Mutates requirements in-place and returns it.
    """
    topic_coverages: list[TopicCoverage] = []

    topics = requirements.required_topics if requirements.required_topics else []
    # Also check must_refuse items have scope evidence
    all_topics = list(topics)

    for topic_str in all_topics:
        # Retrieve evidence
        hits = retriever.retrieve(topic_str)
        evidence_text = ""
        if hits:
            parts = []
            for h in hits[:4]:
                parts.append(
                    f"[{h['document_id']} / {h['locator_type']}:{h['locator_value']}]\n"
                    f"{h['text'][:400]}"
                )
            evidence_text = "\n\n---\n\n".join(parts)
        else:
            evidence_text = "(no relevant evidence found)"

        prompt = GROUNDABILITY_PROMPT.format(
            topic=topic_str, evidence=evidence_text
        )
        try:
            gr, _ = llm.generate_structured(prompt, GroundabilityResult)
            status = CoverageStatus(gr.status)
        except (SchemaValidationError, ValueError):
            gr = GroundabilityResult(
                status="missing",
                notes="Groundability LLM parse error",
            )
            status = CoverageStatus.missing

        # Validate spans against retrieved hits
        validated_spans = []
        hit_texts = {h["record_id"]: h["text"] for h in hits}
        for span_dict in gr.evidence_spans:
            span_text = span_dict.get("span", "")
            doc_id = span_dict.get("document_id", "")
            # Check span is actually in a retrieved hit
            found = any(
                span_text[:50] in h_text
                for h_text in hit_texts.values()
            )
            if found or not span_text:
                validated_spans.append(span_dict)

        tc = TopicCoverage(
            topic=topic_str,
            status=status,
            evidence_spans=validated_spans,
            tool_dependency=gr.tool_dependency,
            notes=gr.notes,
        )
        topic_coverages.append(tc)

    requirements.required_topics = topic_coverages  # type: ignore[assignment]
    requirements.missing_prerequisites = [
        tc.topic
        for tc in topic_coverages
        if tc.status in (CoverageStatus.missing, CoverageStatus.conflicting)
    ]
    return requirements
