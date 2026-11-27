"""ForgeAI evaluation judge – deterministic gates + semantic judge with repeat-judging."""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from pydantic import BaseModel

from forgeai.contracts import (
    AgentResponse,
    CaseResult,
    DimensionScore,
    EvalCase,
    EvalType,
    FailureCategory,
    JudgeVerdict,
    ResponseStatus,
)
from forgeai.llm import LLMClient, SchemaValidationError


# ---------------------------------------------------------------------------
# Deterministic gates
# ---------------------------------------------------------------------------

def run_deterministic_gates(
    case: EvalCase,
    response: AgentResponse,
    retrieved_doc_ids: Optional[set[str]] = None,
) -> tuple[bool, list[str], Optional[FailureCategory]]:
    """Run deterministic checks before calling the semantic judge."""
    failures: list[str] = []
    category: Optional[FailureCategory] = None

    if response.operational_error:
        return False, [f"operational_error: {response.operational_error}"], FailureCategory.operational

    if response.status == ResponseStatus.answered and not response.answer.strip():
        failures.append("empty answer with status=answered")
        category = FailureCategory.prompt_defect

    if retrieved_doc_ids is not None and response.citations:
        for cit in response.citations:
            if cit.document_id and cit.document_id not in retrieved_doc_ids:
                failures.append(f"citation '{cit.document_id}' not in retrieved evidence")
                category = FailureCategory.hallucination

    if case.eval_type == EvalType.refusal and response.status != ResponseStatus.refused:
        failures.append(f"expected status=refused, got {response.status.value}")
        category = FailureCategory.prompt_defect

    if case.eval_type == EvalType.answerable and response.status == ResponseStatus.refused:
        failures.append("wrong_refusal on answerable case")
        category = FailureCategory.wrong_refusal

    # Exact identifier check (e.g., SKU codes, policy IDs like HR-01 or SP-104)
    if case.expected_facts and response.status == ResponseStatus.answered:
        id_pat = re.compile(r"\b[A-Z]{2,5}-\d{2,6}\b|\b[A-Z0-9]{5,12}\b")
        expected_ids: set[str] = set()
        for fact in case.expected_facts:
            expected_ids.update(id_pat.findall(fact))
        if expected_ids:
            found_ids = set(id_pat.findall(response.answer))
            missing_ids = expected_ids - found_ids
            if missing_ids:
                failures.append(f"missing exact identifiers: {sorted(missing_ids)}")
                category = category or FailureCategory.prompt_defect

    return len(failures) == 0, failures, category


# ---------------------------------------------------------------------------
# Semantic judge
# ---------------------------------------------------------------------------

class SemanticJudgeOutput(BaseModel):
    verdict: str  # "pass" | "fail" | "abstain"
    groundedness_passed: bool = True
    correctness_passed: bool = True
    refusal_passed: bool = True
    rationale: str = ""
    unsupported_claims: list[str] = []
    failure_category: Optional[str] = None
    failure_confidence: float = 0.0


JUDGE_PROMPT = """\
You are ForgeAI's evaluation judge. Assess the assistant's response strictly against the evidence and expected facts.

QUESTION: {question}
EVAL TYPE: {eval_type}
EXPECTED STATUS: {expected_status}
EXPECTED FACTS: {expected_facts}
ACCEPTED VARIANTS: {accepted_variants}

ASSISTANT STATUS: {actual_status}
ASSISTANT ANSWER:
{answer}

EVIDENCE PASSAGES:
{evidence_text}

Return JSON only:
{{
  "verdict": "pass" | "fail" | "abstain",
  "groundedness_passed": true/false,
  "correctness_passed": true/false,
  "refusal_passed": true/false,
  "rationale": "brief explanation",
  "unsupported_claims": ["any claim not supported by evidence"],
  "failure_category": "retrieval_miss" | "prompt_defect" | "hallucination" | "wrong_refusal" | null,
  "failure_confidence": 0.0 to 1.0
}}
"""


def _format_evidence(passages: list[dict[str, Any]], max_passages: int = 4) -> str:
    if not passages:
        return "(no evidence retrieved)"
    lines = []
    for i, p in enumerate(passages[:max_passages], 1):
        doc_id = p.get("document_id", "unknown")
        loc = f"{p.get('locator_type', '')}:{p.get('locator_value', '')}"
        text = p.get("text", "")[:350].replace("\n", " ")
        lines.append(f"[{i}] {doc_id} ({loc}): {text}")
    return "\n".join(lines)


def _check_retrieval_hit(case: EvalCase, passages: list[dict[str, Any]]) -> Optional[bool]:
    if not case.evidence_anchors:
        return None
    anchor_docs = {a.document_id for a in case.evidence_anchors}
    retrieved_docs = {p.get("document_id", "") for p in passages}
    return bool(anchor_docs & retrieved_docs)


def judge_case(
    case: EvalCase,
    response: AgentResponse,
    passages: list[dict[str, Any]],
    judge_llm: LLMClient,
    *,
    definition_hash: str = "",
    latency_s: float = 0.0,
    repeat_borderline: bool = True,
) -> CaseResult:
    """Evaluate a single case using deterministic gates + semantic judge."""
    retrieved_doc_ids = {p.get("document_id", "") for p in passages}
    retrieval_hit = _check_retrieval_hit(case, passages)

    gates_ok, gate_failures, gate_cat = run_deterministic_gates(
        case, response, retrieved_doc_ids=retrieved_doc_ids
    )
    if not gates_ok:
        return CaseResult(
            case_id=case.case_id,
            definition_hash=definition_hash,
            verdict=JudgeVerdict.fail,
            dimensions=[
                DimensionScore(
                    name="deterministic_gates",
                    passed=False,
                    rationale="; ".join(gate_failures),
                )
            ],
            failure_category=gate_cat or FailureCategory.prompt_defect,
            failure_confidence=1.0,
            retrieval_hit=retrieval_hit,
            latency_s=latency_s,
            operational_error=response.operational_error,
            agent_response=response,
        )

    def _call_judge(ev_list: list[dict[str, Any]]) -> SemanticJudgeOutput:
        prompt = JUDGE_PROMPT.format(
            question=case.question,
            eval_type=case.eval_type.value,
            expected_status=case.expected_status.value,
            expected_facts=case.expected_facts,
            accepted_variants=case.accepted_variants,
            actual_status=response.status.value,
            answer=response.answer or "(empty)",
            evidence_text=_format_evidence(ev_list),
        )
        out, _ = judge_llm.generate_structured(prompt, SemanticJudgeOutput, role="judge")
        return out

    try:
        out1 = _call_judge(passages)
    except SchemaValidationError as e:
        return CaseResult(
            case_id=case.case_id,
            definition_hash=definition_hash,
            verdict=JudgeVerdict.abstain,
            dimensions=[DimensionScore(name="judge_parse", passed=False, rationale=str(e))],
            failure_category=FailureCategory.operational,
            retrieval_hit=retrieval_hit,
            latency_s=latency_s,
            agent_response=response,
        )

    verdict_map = {
        "pass": JudgeVerdict.pass_,
        "fail": JudgeVerdict.fail,
        "abstain": JudgeVerdict.abstain,
    }
    verdict = verdict_map.get(out1.verdict.lower(), JudgeVerdict.abstain)
    repeat_judged = False

    # Repeat-judge borderline cases (low confidence or abstain or unsupported claims) with reversed evidence
    is_borderline = (0.3 <= out1.failure_confidence <= 0.7) or verdict == JudgeVerdict.abstain
    if repeat_borderline and is_borderline and len(passages) > 1:
        repeat_judged = True
        try:
            out2 = _call_judge(list(reversed(passages)))
            verdict2 = verdict_map.get(out2.verdict.lower(), JudgeVerdict.abstain)
            if verdict != verdict2:
                verdict = JudgeVerdict.disagreement
        except SchemaValidationError:
            pass

    failure_cat: Optional[FailureCategory] = None
    if verdict in (JudgeVerdict.fail, JudgeVerdict.disagreement):
        if out1.failure_category:
            try:
                failure_cat = FailureCategory(out1.failure_category)
            except ValueError:
                failure_cat = FailureCategory.prompt_defect
        elif retrieval_hit is False:
            failure_cat = FailureCategory.retrieval_miss
        elif out1.unsupported_claims:
            failure_cat = FailureCategory.hallucination
        else:
            failure_cat = FailureCategory.prompt_defect

    dims = [
        DimensionScore(
            name="groundedness",
            passed=out1.groundedness_passed,
            rationale=out1.rationale,
            unsupported_claims=out1.unsupported_claims,
        ),
        DimensionScore(name="correctness", passed=out1.correctness_passed),
        DimensionScore(name="refusal_accuracy", passed=out1.refusal_passed),
    ]

    return CaseResult(
        case_id=case.case_id,
        definition_hash=definition_hash,
        verdict=verdict,
        dimensions=dims,
        failure_category=failure_cat,
        failure_confidence=out1.failure_confidence,
        retrieval_hit=retrieval_hit,
        latency_s=latency_s,
        repeat_judged=repeat_judged,
        agent_response=response,
    )


def validate_controls(
    controls: list[dict[str, Any]],
    agent_fn: Callable[[str], tuple[AgentResponse, list[dict[str, Any]]]],
    judge_llm: LLMClient,
    definition_hash: str = "",
) -> dict[str, Any]:
    """Validate hand-labelled control cases. Returns accuracy and false_pass_rate."""
    results = []
    false_passes = 0
    for ctrl in controls:
        question = ctrl["question"]
        expected_verdict = ctrl.get("expected_verdict", "pass")
        response, passages = agent_fn(question)
        case = EvalCase(
            case_id=ctrl.get("case_id", ctrl.get("id", question[:20])),
            eval_type=EvalType(ctrl.get("eval_type", "answerable")),
            question=question,
            expected_status=ResponseStatus(ctrl.get("expected_status", "answered")),
            expected_facts=ctrl.get("expected_facts", []),
        )
        res = judge_case(
            case, response, passages, judge_llm,
            definition_hash=definition_hash, repeat_borderline=False,
        )
        actual = "pass" if res.verdict == JudgeVerdict.pass_ else "fail"
        correct = actual == expected_verdict
        if not correct and expected_verdict == "fail":
            false_passes += 1
        results.append({
            "case_id": case.case_id,
            "expected": expected_verdict,
            "actual": actual,
            "correct": correct,
        })

    n = len(results)
    return {
        "n": n,
        "passes": sum(1 for r in results if r["actual"] == "pass"),
        "accuracy": sum(1 for r in results if r["correct"]) / n if n else 0.0,
        "false_pass_rate": false_passes / n if n else 0.0,
        "results": results,
    }
