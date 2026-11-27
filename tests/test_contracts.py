"""Tests for ForgeAI Pydantic contracts."""
from forgeai.contracts import (
    AgentDefinition,
    AgentResponse,
    CaseResult,
    EvalCase,
    EvalType,
    JudgeVerdict,
    ResponseStatus,
    RunManifest,
    StopReason,
)


def test_agent_definition_hashes():
    defn = AgentDefinition(
        agent_id="hr-bot",
        runtime_model="qwen2.5:7b",
        system_prompt="You are an HR policy assistant.",
        source_manifest="bundle/manifest.json",
    )
    defn.compute_hashes()
    assert len(defn.prompt_hash) == 16
    assert len(defn.definition_hash) == 16


def test_stop_reason_includes_paused_quota():
    assert StopReason.paused_quota.value == "paused_quota"


def test_run_manifest_defaults():
    m = RunManifest(
        run_id="run-123",
        runtime_model="qwen2.5:7b",
        judge_model="gemma3:4b",
        stop_status=StopReason.gate_passed,
    )
    assert m.profile == "ollama"
    assert m.demo_mode is False
    assert m.token_usage == {}


def test_eval_case_and_response():
    case = EvalCase(
        case_id="c1",
        eval_type=EvalType.answerable,
        question="How many vacation days do full-time staff get?",
        expected_status=ResponseStatus.answered,
        expected_facts=["20 days"],
    )
    resp = AgentResponse(status=ResponseStatus.answered, answer="Full-time staff receive 20 days.")
    res = CaseResult(case_id=case.case_id, definition_hash="abc", verdict=JudgeVerdict.pass_, agent_response=resp)
    assert res.verdict == JudgeVerdict.pass_
