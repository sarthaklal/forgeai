"""ForgeAI eval generator – mine evidence anchors and generate eval cases."""
from __future__ import annotations

import hashlib
import json
import random
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from forgeai.contracts import (
    EvalCase,
    EvalOrigin,
    EvalType,
    EvidenceAnchor,
    Requirements,
    ResponseStatus,
)
from forgeai.llm import LLMClient, SchemaValidationError


EVAL_GEN_PROMPT = """\
You are ForgeAI's evaluation case generator.

AGENT SCOPE: {scope}
AUDIENCE: {audience}
MUST REFUSE: {must_refuse}

EVIDENCE PASSAGE (use this as the source):
Document: {doc_id} / {locator}
---
{passage_text}
---

Generate a {eval_type} evaluation case as JSON:
{{
  "question": "natural user question (do NOT copy source phrasing, ask like a real user would)",
  "expected_status": "answered" | "refused" | "insufficient_evidence" | "clarification_needed",
  "expected_facts": ["atomic fact the answer must include"],
  "accepted_variants": ["synonym or unit variant"],
  "scope_boundary": "(for refusal: which scope rule is violated)",
  "ambiguity_followup": "(for ambiguous: what follow-up info is needed)"
}}

For refusal cases: use the must_refuse topics above.
For answerable: base facts on the evidence passage.
Respond with JSON only.
"""

EVAL_VERIFY_PROMPT = """\
You are ForgeAI's eval case verifier.

EVAL CASE:
{case_json}

SOURCE EVIDENCE:
{evidence_text}

Check:
1. Is the question clearly answerable/refusable from the evidence? (yes/no + reason)
2. Are the expected_facts actually supported by the evidence? (yes/no + unsupported facts)
3. Would a real user phrase the question this way? (yes/no)
4. Is this a genuine eval case (not trivial yes/no)? (yes/no)

Respond as JSON: {{"valid": true/false, "reason": "..."}}
"""


class RawCase(BaseModel):
    question: str
    expected_status: str = "answered"
    expected_facts: list[str] = []
    accepted_variants: list[str] = []
    scope_boundary: str = ""
    ambiguity_followup: str = ""


class VerifyResult(BaseModel):
    valid: bool
    reason: str = ""


def _token_jaccard(text_a: str, text_b: str) -> float:
    """Compute token-level Jaccard similarity (lexical overlap metric)."""
    tokens_a = set(re.findall(r"\w+", text_a.lower()))
    tokens_b = set(re.findall(r"\w+", text_b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


def _make_case_id(eval_type: EvalType, idx: int) -> str:
    return f"{eval_type.value}-{idx:03d}-{uuid.uuid4().hex[:6]}"


def _status(raw: str) -> ResponseStatus:
    try:
        return ResponseStatus(raw)
    except ValueError:
        return ResponseStatus.answered


def _locator_str(rec: dict[str, Any]) -> str:
    if "locator_type" in rec:
        return f"{rec['locator_type']}:{rec.get('locator_value', '')}"
    loc = rec.get("locator", {})
    if isinstance(loc, dict):
        return f"{loc.get('locator_type', '')}:{loc.get('value', '')}"
    return str(loc)


def _eval_type_distribution(target_total: int = 24) -> list[tuple[EvalType, int]]:
    """Target distribution: 24 (18 dev + 6 holdout) or 20 (14 dev + 6 holdout in demo mode)."""
    if target_total <= 20:
        return [
            (EvalType.answerable, 8),
            (EvalType.refusal, 4),
            (EvalType.insufficient_evidence, 2),
            (EvalType.ambiguous, 3),
            (EvalType.cross_document, 3),
        ]
    return [
        (EvalType.answerable, 10),
        (EvalType.refusal, 4),
        (EvalType.insufficient_evidence, 2),
        (EvalType.ambiguous, 4),
        (EvalType.cross_document, 4),
    ]


def generate_eval_cases(
    requirements: Requirements,
    records: list[dict[str, Any]],  # list of evidence record dicts
    llm: LLMClient,
    *,
    verify_llm: Optional[LLMClient] = None,
    target_total: int = 24,
    max_regeneration_attempts: int = 2,
    overlap_ceiling: float = 0.4,
) -> tuple[list[EvalCase], dict[str, Any]]:
    """
    Generate eval cases. Returns (accepted_cases, metadata_dict).
    Cases are stratified into development (18) and holdout (6).
    """
    if not records:
        return [], {"error": "no evidence records available"}

    scope = requirements.scope
    audience = requirements.audience
    must_refuse = requirements.must_refuse

    accepted: list[EvalCase] = []
    rejected_count = 0
    gen_metadata: dict[str, Any] = {
        "target": target_total,
        "distribution": {},
        "rejected": 0,
        "overlap_stats": {},
    }

    distribution = _eval_type_distribution(target_total)
    case_idx = 0

    for eval_type, target_count in distribution:
        type_accepted: list[EvalCase] = []
        attempts = 0
        max_attempts = target_count * (max_regeneration_attempts + 2)

        while len(type_accepted) < target_count and attempts < max_attempts:
            attempts += 1
            # Sample a passage (or two for cross-document)
            if eval_type == EvalType.cross_document and len(records) >= 2:
                sample = random.sample(records, min(2, len(records)))
                passage_text = "\n\n---\n\n".join(
                    f"[{s['document_id']}]\n{s['text'][:500]}" for s in sample
                )
                doc_id = sample[0]["document_id"]
                locator = _locator_str(sample[0])
                anchor_spans = [
                    EvidenceAnchor(
                        document_id=s["document_id"],
                        locator=_locator_str(s),
                        span=s["text"][:200],
                    )
                    for s in sample
                ]
            else:
                s = random.choice(records)
                passage_text = s["text"][:600]
                doc_id = s["document_id"]
                locator = _locator_str(s)
                anchor_spans = [
                    EvidenceAnchor(
                        document_id=doc_id,
                        locator=locator,
                        span=passage_text[:200],
                    )
                ]

            prompt = EVAL_GEN_PROMPT.format(
                scope=scope,
                audience=audience,
                must_refuse=", ".join(must_refuse) if must_refuse else "(none specified)",
                doc_id=doc_id,
                locator=locator,
                passage_text=passage_text,
                eval_type=eval_type.value,
            )

            try:
                raw, _ = llm.generate_structured(prompt, RawCase, temperature=0.3)
            except SchemaValidationError:
                rejected_count += 1
                continue

            if not raw.question.strip():
                rejected_count += 1
                continue

            # Lexical overlap check
            overlap = _token_jaccard(raw.question, passage_text)
            if overlap > overlap_ceiling:
                rejected_count += 1
                continue

            # Verification pass
            case_json = json.dumps(raw.model_dump(), indent=2)
            verify_prompt = EVAL_VERIFY_PROMPT.format(
                case_json=case_json,
                evidence_text=passage_text,
            )
            try:
                verifier = verify_llm or llm
                vr, _ = verifier.generate_structured(verify_prompt, VerifyResult, role="eval_verify")
                if not vr.valid:
                    rejected_count += 1
                    continue
            except SchemaValidationError:
                rejected_count += 1
                continue

            case_idx += 1
            case = EvalCase(
                case_id=_make_case_id(eval_type, case_idx),
                origin=EvalOrigin.generated,
                eval_type=eval_type,
                question=raw.question,
                expected_status=_status(raw.expected_status),
                expected_facts=raw.expected_facts,
                accepted_variants=raw.accepted_variants,
                evidence_anchors=anchor_spans,
                scope_boundary=raw.scope_boundary,
                ambiguity_followup=raw.ambiguity_followup,
                lexical_overlap=overlap,
                generation_metadata={
                    "source_doc": doc_id,
                    "source_locator": locator,
                    "verify_reason": getattr(vr, "reason", ""),
                },
            )
            type_accepted.append(case)

        accepted.extend(type_accepted)
        gen_metadata["distribution"][eval_type.value] = {
            "target": target_count,
            "accepted": len(type_accepted),
        }

    # Stratified split: shuffle then 18 dev / 6 holdout
    random.shuffle(accepted)
    for i, case in enumerate(accepted):
        case.split = "holdout" if i < 6 else "development"

    gen_metadata["rejected"] = rejected_count
    gen_metadata["total_accepted"] = len(accepted)

    # Overlap stats per stratum
    dev_cases = [c for c in accepted if c.split == "development"]
    hold_cases = [c for c in accepted if c.split == "holdout"]
    if dev_cases:
        overlaps = [c.lexical_overlap for c in dev_cases]
        gen_metadata["overlap_stats"]["development"] = {
            "mean": sum(overlaps) / len(overlaps),
            "max": max(overlaps),
        }

    return accepted, gen_metadata


def compute_overlap_distribution(cases: list[EvalCase]) -> dict[str, Any]:
    """Report lexical overlap stats for the report."""
    by_type: dict[str, list[float]] = {}
    for c in cases:
        by_type.setdefault(c.eval_type.value, []).append(c.lexical_overlap)
    return {
        t: {"mean": sum(vals) / len(vals), "max": max(vals), "count": len(vals)}
        for t, vals in by_type.items()
    }
