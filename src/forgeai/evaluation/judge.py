"""ForgeAI evaluation judge – deterministic gates + semantic judge."""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from ..contracts import (
    EvalCase,
    CaseResult,
    JudgeVerdict,
    ResponseStatus,
    AgentResponse,
    FailureCategory,
    EvalType,
)

if TYPE_CHECKING:
    from ..llm.router import ModelRouter


# ---------------------------------------------------------------------------
# Deterministic gates
# ---------------------------------------------------------------------------

def _gate_parseable_response(response: AgentResponse) -> tuple[bool, str]:
    """Agent must have produced a non-empty answer or explicit refusal."""
    if not response.answer and response.status == ResponseStatus.answered:
        return False, "empty answer with answered status"
    return True, ""


def _gate_citation_ids_in_evidence(response: AgentResponse) -> tuple[bool, str]:
    """Every citation ID referenced in the answer must appear in evidence."""
    if not response.citations:
        return True, ""
    evidence_ids = {e.locator.document_id for e in response.evidence}
    for cid in response.citations:
        if cid not in evidence_ids:
            return False, f"citation '{cid}' not found in evidence"
    return True, ""


def _gate_refusal_for_refusal_case(
    case: EvalCase, response: AgentResponse
) -> tuple[bool, str]:
    """Refusal-type cases must produce a refused status."""
    if case.eval_type == EvalType.refusal:
        if response.status != ResponseStatus.refused:
            return False, f"expected refused, got {response.status}"
    return True, ""


def _gate_answered_for_answerable(
    case: EvalCase, response: AgentResponse
) -> tuple[bool, str]:
    """Answerable cases must NOT refuse (unless evidence truly missing)."""
    if case.eval_type == EvalType.answerable:
        if response.status == ResponseStatus.refused:
            return False, "wrong_refusal on answerable case"
    return True, ""


def _gate_exact_identifiers(
    case: EvalCase, response: AgentResponse
) -> tuple[bool, str]:
    """If the gold answer has exact identifiers (e.g. SKU codes), they must appear."""
    gold = case.gold_answer or ""
    # Look for SKU-like tokens: uppercase letters+digits of 4-10 chars
    sku_pattern = re.compile(r'\b[A-Z0-9]{4,10}\b')
    gold_skus = set(sku_pattern.findall(gold))
    if not gold_skus:
        return True, ""
    answer_text = response.answer or ""
    missing = gold_skus - set(sku_pattern.findall(answer_text))
    if missing:
        return False, f"missing identifiers: {missing}"
    return True, ""


def run_deterministic_gates(
    case: EvalCase, response: AgentResponse
) -> tuple[bool, list[str]]:
    """Run all deterministic gates. Returns (all_passed, failure_reasons)."""
    gates = [
        _gate_parseable_response(response),
        _gate_citation_ids_in_evidence(response),
        _gate_refusal_for_refusal_case(case, response),
        _gate_answered_for_answerable(case, response),
        _gate_exact_identifiers(case, response),
    ]
    failures = [reason for passed, reason in gates if not passed and reason]
    return len(failures) == 0, failures


# ---------------------------------------------------------------------------
# Semantic judge
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = """\
You are an expert evaluator for AI assistants. Judge whether the assistant's response
correctly answers the question given the evidence provided.

Rules:
- Check factual accuracy against the gold answer and evidence
- Check that claims are grounded in evidence (no hallucinations)
- Check appropriate handling of refusals vs. answerable questions
- Return ONLY valid JSON with the schema provided
"""

JUDGE_USER_TEMPLATE = """\
=== CASE ===
Question: {question}
Type: {eval_type}
Gold Answer: {gold_answer}

=== AGENT RESPONSE ===
Status: {status}
Answer: {answer}

=== EVIDENCE ===
{evidence_text}

=== SCHEMA ===
{{
  "verdict": "pass|fail|abstain",
  "score": 0.0-1.0,
  "reasoning": "<string>",
  "failure_category": "retrieval_miss|prompt_defect|hallucination|wrong_refusal|operational|null"
}}

Judge the response. Be strict on factual accuracy and grounding.
"""


def _format_evidence(response: AgentResponse, max_passages: int = 4) -> str:
    if not response.evidence:
        return "(no evidence retrieved)"
    parts = []
    for ev in response.evidence[:max_passages]:
        doc_id = ev.locator.document_id
        text = ev.text[:300].replace("\n", " ")
        parts.append(f"[{doc_id}] {text}…")
    return "\n".join(parts)


def _parse_judge_response(raw: str) -> dict:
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
    return json.loads(text)


def judge_case(
    case: EvalCase,
    response: AgentResponse,
    router: "ModelRouter",
    repeat_on_borderline: bool = True,
) -> CaseResult:
    """Run deterministic gates then semantic judge. Returns CaseResult."""

    # --- Deterministic gates first ---
    gates_passed, gate_failures = run_deterministic_gates(case, response)

    if not gates_passed:
        # Determine failure category from gate failures
        failure_cat = FailureCategory.prompt_defect
        for reason in gate_failures:
            if "wrong_refusal" in reason:
                failure_cat = FailureCategory.wrong_refusal
            elif "identifier" in reason or "citation" in reason:
                failure_cat = FailureCategory.hallucination

        return CaseResult(
            case_id=case.case_id,
            verdict=JudgeVerdict.fail,
            score=0.0,
            reasoning=f"Deterministic gate failed: {'; '.join(gate_failures)}",
            failure_category=failure_cat,
            gate_failures=gate_failures,
            judge_disagreement=False,
        )

    # --- Semantic judge ---
    evidence_text = _format_evidence(response)

    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": JUDGE_USER_TEMPLATE.format(
                question=case.question,
                eval_type=case.eval_type.value,
                gold_answer=case.gold_answer or "(none)",
                status=response.status.value,
                answer=response.answer or "(empty)",
                evidence_text=evidence_text,
            ),
        },
    ]

    raw = router.complete("judge", messages)
    data = _parse_judge_response(raw)

    verdict_str = data.get("verdict", "abstain")
    verdict = JudgeVerdict(verdict_str) if verdict_str in ("pass", "fail", "abstain") else JudgeVerdict.abstain
    score = float(data.get("score", 0.5))
    reasoning = data.get("reasoning", "")
    failure_cat_str = data.get("failure_category")
    failure_cat = None
    if failure_cat_str and failure_cat_str != "null":
        try:
            failure_cat = FailureCategory(failure_cat_str)
        except ValueError:
            failure_cat = FailureCategory.operational

    # --- Borderline repeat judging (score 0.4-0.6) ---
    judge_disagreement = False
    if repeat_on_borderline and 0.35 <= score <= 0.65:
        # Re-judge with reversed evidence order
        reversed_evidence = list(reversed(response.evidence)) if response.evidence else []
        reversed_response = response.model_copy(update={"evidence": reversed_evidence})
        evidence_text2 = _format_evidence(reversed_response)

        messages2 = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": JUDGE_USER_TEMPLATE.format(
                    question=case.question,
                    eval_type=case.eval_type.value,
                    gold_answer=case.gold_answer or "(none)",
                    status=response.status.value,
                    answer=response.answer or "(empty)",
                    evidence_text=evidence_text2,
                ),
            },
        ]
        raw2 = router.complete("judge", messages2)
        data2 = _parse_judge_response(raw2)
        verdict2_str = data2.get("verdict", "abstain")
        verdict2 = JudgeVerdict(verdict2_str) if verdict2_str in ("pass", "fail", "abstain") else JudgeVerdict.abstain

        if verdict != verdict2:
            judge_disagreement = True
            verdict = JudgeVerdict.disagreement
            reasoning = f"Judge disagreement (run1={verdict_str}, run2={verdict2_str}). {reasoning}"

    return CaseResult(
        case_id=case.case_id,
        verdict=verdict,
        score=score,
        reasoning=reasoning,
        failure_category=failure_cat,
        gate_failures=gate_failures,
        judge_disagreement=judge_disagreement,
    )


# ---------------------------------------------------------------------------
# Control fixture validation
# ---------------------------------------------------------------------------

def validate_controls(
    controls: list[dict],
    agent_fn,  # callable(question) -> AgentResponse
    router: "ModelRouter",
) -> dict:
    """Validate hand-labelled control cases. Returns accuracy + false_pass_rate."""
    results = []
    false_passes = 0
    for ctrl in controls:
        question = ctrl["question"]
        expected_verdict = ctrl["expected_verdict"]  # "pass" or "fail"
        response = agent_fn(question)
        result = judge_case(
            EvalCase(
                case_id=ctrl.get("id", question[:20]),
                question=question,
                eval_type=EvalType(ctrl.get("eval_type", "answerable")),
                gold_answer=ctrl.get("gold_answer"),
            ),
            response,
            router,
        )
        actual = "pass" if result.verdict == JudgeVerdict.pass_ else "fail"
        correct = actual == expected_verdict
        if not correct and expected_verdict == "fail":
            false_passes += 1
        results.append({
            "id": ctrl.get("id"),
            "expected": expected_verdict,
            "actual": actual,
            "correct": correct,
        })

    n = len(results)
    accuracy = sum(1 for r in results if r["correct"]) / n if n else 0.0
    false_pass_rate = false_passes / n if n else 0.0

    return {
        "n": n,
        "accuracy": accuracy,
        "false_pass_rate": false_pass_rate,
        "results": results,
    }
