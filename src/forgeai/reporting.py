"""ForgeAI reporting – Wilson CI, scorecard, report.md generation."""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from forgeai.contracts import (
    CaseResult,
    CategoryRate,
    EvalCase,
    FailureCategory,
    JudgeVerdict,
    PatchRecord,
    RunManifest,
    Scorecard,
    StopReason,
    WilsonInterval,
)


def wilson_interval(k: int, n: int, z: float = 1.96) -> WilsonInterval:
    """95% Wilson score interval for k successes out of n trials."""
    if n == 0:
        return WilsonInterval(lower=0.0, upper=1.0, n=0, k=0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return WilsonInterval(
        lower=round(max(0.0, centre - spread), 4),
        upper=round(min(1.0, centre + spread), 4),
        n=n,
        k=k,
    )


def build_scorecard(
    *,
    agent_id: str,
    definition_hash: str,
    dev_results: list[CaseResult],
    dev_cases: Optional[list[EvalCase]] = None,
    holdout_results: Optional[list[CaseResult]] = None,
    control_results: Optional[dict[str, Any]] = None,
    stop_reason: StopReason = StopReason.gate_passed,
    iterations: int = 0,
    patches: Optional[list[PatchRecord]] = None,
) -> Scorecard:
    """Build a complete Scorecard from dev, holdout, and control results."""
    dev_n = len(dev_results)
    dev_k = sum(1 for r in dev_results if r.verdict == JudgeVerdict.pass_)
    dev_rate = round(dev_k / dev_n, 4) if dev_n else 0.0

    hold_n = len(holdout_results) if holdout_results is not None else None
    hold_k = (
        sum(1 for r in holdout_results if r.verdict == JudgeVerdict.pass_)
        if holdout_results is not None
        else None
    )
    hold_rate = round(hold_k / hold_n, 4) if (hold_n and hold_k is not None) else (0.0 if hold_n == 0 else None)
    hold_wilson = wilson_interval(hold_k, hold_n) if (hold_n is not None and hold_k is not None) else None

    ctrl_n = control_results.get("n") if control_results else None
    ctrl_k = control_results.get("passes") if control_results else None
    ctrl_rate = round(ctrl_k / ctrl_n, 4) if (ctrl_n and ctrl_k is not None) else None

    # Category rates from dev_cases + dev_results
    category_rates: list[CategoryRate] = []
    if dev_cases:
        case_type_by_id = {c.case_id: c.eval_type.value for c in dev_cases}
        grouped: dict[str, list[CaseResult]] = {}
        for r in dev_results:
            cat = case_type_by_id.get(r.case_id, "unknown")
            grouped.setdefault(cat, []).append(r)
        for cat, items in sorted(grouped.items()):
            tot = len(items)
            pas = sum(1 for r in items if r.verdict == JudgeVerdict.pass_)
            category_rates.append(
                CategoryRate(
                    category=cat,
                    passed=pas,
                    total=tot,
                    rate=round(pas / tot, 4) if tot else 0.0,
                    wilson=wilson_interval(pas, tot),
                )
            )

    all_results = list(dev_results) + list(holdout_results or [])
    hits = [r.retrieval_hit for r in all_results if r.retrieval_hit is not None]
    retrieval_hit_at_k = round(sum(1 for h in hits if h) / len(hits), 4) if hits else None

    unsupported_claims = sum(
        len(d.unsupported_claims)
        for r in all_results
        for d in r.dimensions
    )
    wrong_refusals = sum(1 for r in all_results if r.failure_category == FailureCategory.wrong_refusal)
    abstentions = sum(1 for r in all_results if r.verdict == JudgeVerdict.abstain)
    disagreements = sum(1 for r in all_results if r.verdict == JudgeVerdict.disagreement)
    op_errors = sum(1 for r in all_results if r.operational_error)
    latencies = [r.latency_s for r in all_results if r.latency_s > 0]
    mean_latency = round(sum(latencies) / len(latencies), 3) if latencies else 0.0

    return Scorecard(
        agent_id=agent_id,
        definition_hash=definition_hash,
        development_pass_count=dev_k,
        development_total=dev_n,
        development_rate=dev_rate,
        development_wilson=wilson_interval(dev_k, dev_n),
        holdout_pass_count=hold_k,
        holdout_total=hold_n,
        holdout_rate=hold_rate,
        holdout_wilson=hold_wilson,
        controls_pass_count=ctrl_k,
        controls_total=ctrl_n,
        controls_rate=ctrl_rate,
        category_rates=category_rates,
        retrieval_hit_at_k=retrieval_hit_at_k,
        unsupported_claim_count=unsupported_claims,
        wrong_refusal_count=wrong_refusals,
        judge_abstention_count=abstentions,
        judge_disagreement_count=disagreements,
        operational_error_count=op_errors,
        mean_latency_s=mean_latency,
        stop_reason=stop_reason,
        iterations=iterations,
        patches=patches or [],
    )


def lexical_overlap(question: str, answer: str) -> float:
    q_tokens = set(re.findall(r"\w+", question.lower()))
    a_tokens = set(re.findall(r"\w+", answer.lower()))
    if not q_tokens or not a_tokens:
        return 0.0
    return len(q_tokens & a_tokens) / len(q_tokens | a_tokens)


def generate_report(
    manifest: RunManifest,
    scorecard: Scorecard,
    control_results: Optional[dict[str, Any]] = None,
    overlap_stats: Optional[dict[str, Any]] = None,
    output_path: Optional[Path] = None,
) -> str:
    """Generate report.md with Wilson CIs, token usage, repair history, and limitations."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# ForgeAI Run Report",
        "",
        f"**Run ID:** `{manifest.run_id}`  ",
        f"**Agent ID:** `{scorecard.agent_id}`  ",
        f"**Generated:** {now}  ",
        f"**Profile:** `{manifest.profile}` (`{manifest.runtime_model}` runtime / `{manifest.judge_model}` judge)  ",
        f"**Demo mode:** {manifest.demo_mode}  ",
        f"**Stop status:** `{manifest.stop_status.value}`  ",
        f"**Wall time:** {manifest.wall_time_s:.1f}s  ",
        "",
        "---",
        "",
        "## Evaluation Scorecard",
        "",
        "| Split | Passed / Total | Pass Rate | 95% Wilson CI |",
        "|-------|----------------|-----------|---------------|",
        (
            f"| Development | {scorecard.development_pass_count} / {scorecard.development_total} "
            f"| {scorecard.development_rate:.1%} "
            f"| [{scorecard.development_wilson.lower:.1%}, {scorecard.development_wilson.upper:.1%}] |"
        ),
    ]

    if scorecard.holdout_total is not None and scorecard.holdout_wilson is not None:
        lines.append(
            f"| Holdout | {scorecard.holdout_pass_count} / {scorecard.holdout_total} "
            f"| {scorecard.holdout_rate:.1%} "
            f"| [{scorecard.holdout_wilson.lower:.1%}, {scorecard.holdout_wilson.upper:.1%}] |"
        )

    lines += [
        "",
        "> **Note:** One case = 5.6pp (dev, n=18) / 16.7pp (holdout, n=6). Confidence intervals are wide — interpret directionally.",
        "",
        f"- **Unsupported claims:** {scorecard.unsupported_claim_count}",
        f"- **Wrong refusals:** {scorecard.wrong_refusal_count}",
        f"- **Judge abstentions / disagreements:** {scorecard.judge_abstention_count} / {scorecard.judge_disagreement_count}",
        f"- **Mean latency:** {scorecard.mean_latency_s:.2f}s",
    ]
    if scorecard.retrieval_hit_at_k is not None:
        lines.append(f"- **Retrieval Hit@K:** {scorecard.retrieval_hit_at_k:.1%}")
    lines.append("")

    if scorecard.category_rates:
        lines += [
            "### Category Breakdown (Development)",
            "",
            "| Category | Passed / Total | Rate | 95% Wilson CI |",
            "|----------|----------------|------|---------------|",
        ]
        for cr in scorecard.category_rates:
            lines.append(
                f"| `{cr.category}` | {cr.passed} / {cr.total} | {cr.rate:.1%} "
                f"| [{cr.wilson.lower:.1%}, {cr.wilson.upper:.1%}] |"
            )
        lines.append("")

    if control_results:
        lines += [
            "## Control Cases",
            "",
            f"- **Total:** {control_results.get('n', 0)}",
            f"- **Accuracy:** {control_results.get('accuracy', 0):.1%}",
            f"- **False-pass rate:** {control_results.get('false_pass_rate', 0):.1%}",
            "",
        ]

    if overlap_stats:
        lines += [
            "## Lexical Overlap Distribution",
            "",
            "| Type | Mean Overlap | Max Overlap | Count |",
            "|------|--------------|-------------|-------|",
        ]
        for t, st in sorted(overlap_stats.items()):
            lines.append(f"| `{t}` | {st.get('mean', 0):.3f} | {st.get('max', 0):.3f} | {st.get('count', '-')} |")
        lines.append("")

    if manifest.token_usage:
        lines += [
            "## Token Usage by Role",
            "",
            "| Role | Total Tokens |",
            "|------|--------------|",
        ]
        for role, tok in sorted(manifest.token_usage.items()):
            lines.append(f"| `{role}` | {tok:,} |")
        lines.append("")

    if scorecard.patches:
        lines += [
            "## Repair Iterations",
            "",
            "| Iter | Category | Before | After | Decision |",
            "|------|----------|--------|-------|----------|",
        ]
        for p in scorecard.patches:
            lines.append(
                f"| {p.iteration} | `{p.failure_category.value}` | {p.before_pass_count} "
                f"| {p.after_pass_count} | `{p.decision.value}` |"
            )
        lines.append("")

    limitations = manifest.known_limitations or [
        "Small sample sizes (14-18 dev, 6 holdout) produce wide Wilson intervals.",
        "Local/hosted LLM judges exhibit non-zero variance across runs.",
        "Generated eval cases come from the indexed corpus and may be simpler than real queries.",
    ]
    lines += ["## Known Limitations", ""]
    for lim in limitations:
        lines.append(f"- {lim}")
    lines.append("")

    report_md = "\n".join(lines)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report_md)
    return report_md
