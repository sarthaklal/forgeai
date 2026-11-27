"""Tests for Wilson intervals and scorecard math."""
from forgeai.contracts import CaseResult, JudgeVerdict
from forgeai.reporting import build_scorecard, wilson_interval


def test_wilson_interval_bounds():
    w0 = wilson_interval(0, 10)
    assert w0.lower == 0.0
    assert 0.0 < w0.upper < 0.5

    w_half = wilson_interval(9, 18)
    assert 0.25 < w_half.lower < 0.5 < w_half.upper < 0.75


def test_build_scorecard_counts():
    results = [
        CaseResult(case_id="1", definition_hash="h", verdict=JudgeVerdict.pass_),
        CaseResult(case_id="2", definition_hash="h", verdict=JudgeVerdict.pass_),
        CaseResult(case_id="3", definition_hash="h", verdict=JudgeVerdict.fail),
    ]
    sc = build_scorecard(agent_id="a1", definition_hash="h", dev_results=results)
    assert sc.development_pass_count == 2
    assert sc.development_total == 3
    assert abs(sc.development_rate - 0.6667) < 0.001
