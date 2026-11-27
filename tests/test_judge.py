"""Tests for deterministic judge gates and promotion rules."""
from forgeai.contracts import (
    AgentResponse,
    CaseResult,
    Citation,
    EvalCase,
    EvalType,
    FailureCategory,
    JudgeVerdict,
    PromotionDecision,
    ResponseStatus,
)
from forgeai.evaluation.judge import run_deterministic_gates
from forgeai.optimization import evaluate_promotion


def test_deterministic_gates_catch_hallucinated_citation():
    case = EvalCase(
        case_id="c1",
        eval_type=EvalType.answerable,
        question="What is the part code?",
        expected_status=ResponseStatus.answered,
        expected_facts=["Part SP-104 costs $45"],
    )
    resp = AgentResponse(
        status=ResponseStatus.answered,
        answer="Part SP-104 costs $45.",
        citations=[Citation(document_id="fake_doc.pdf", locator="page:1")],
    )
    ok, failures, cat = run_deterministic_gates(case, resp, retrieved_doc_ids={"real_doc.pdf"})
    assert not ok
    assert cat == FailureCategory.hallucination


def test_deterministic_gates_catch_wrong_refusal():
    case = EvalCase(
        case_id="c2",
        eval_type=EvalType.answerable,
        question="How do I submit expenses?",
        expected_status=ResponseStatus.answered,
    )
    resp = AgentResponse(status=ResponseStatus.refused, answer="I cannot answer that.")
    ok, _, cat = run_deterministic_gates(case, resp, retrieved_doc_ids=set())
    assert not ok
    assert cat == FailureCategory.wrong_refusal


def test_promotion_requires_two_pass_gain():
    before = [
        CaseResult(case_id="1", definition_hash="a", verdict=JudgeVerdict.pass_),
        CaseResult(case_id="2", definition_hash="a", verdict=JudgeVerdict.fail),
        CaseResult(case_id="3", definition_hash="a", verdict=JudgeVerdict.fail),
    ]
    after_one = [
        CaseResult(case_id="1", definition_hash="b", verdict=JudgeVerdict.pass_),
        CaseResult(case_id="2", definition_hash="b", verdict=JudgeVerdict.pass_),
        CaseResult(case_id="3", definition_hash="b", verdict=JudgeVerdict.fail),
    ]
    after_two = [
        CaseResult(case_id="1", definition_hash="b", verdict=JudgeVerdict.pass_),
        CaseResult(case_id="2", definition_hash="b", verdict=JudgeVerdict.pass_),
        CaseResult(case_id="3", definition_hash="b", verdict=JudgeVerdict.pass_),
    ]
    assert evaluate_promotion(before, after_one, FailureCategory.prompt_defect) == PromotionDecision.inconclusive
    assert evaluate_promotion(before, after_two, FailureCategory.prompt_defect) == PromotionDecision.promoted
