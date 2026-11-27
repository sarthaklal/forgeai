"""ForgeAI reporting – Wilson CI, scorecard, report.md generation."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import (
    CaseResult,
    JudgeVerdict,
    Scorecard,
    RunManifest,
)


# ---------------------------------------------------------------------------
# Wilson confidence interval
# ---------------------------------------------------------------------------

def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion.
    
    Returns (lower, upper) in [0, 1].
    One case = approx 5.6pp (dev, n=18) / 16.7pp (holdout, n=6).
    """
    if n == 0:
        return (0.0, 1.0)
    p_hat = successes / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    spread = z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - spread), min(1.0, centre + spread))


# ---------------------------------------------------------------------------
# Scorecard builder
# ---------------------------------------------------------------------------

def build_scorecard(
    results: list[CaseResult],
    split: str = "dev",
    agent_id: str = "",
    iteration: int = 0,
) -> Scorecard:
    n = len(results)
    passes = sum(1 for r in results if r.verdict == JudgeVerdict.pass_)
    fails = sum(1 for r in results if r.verdict == JudgeVerdict.fail)
    abstains = sum(1 for r in results if r.verdict == JudgeVerdict.abstain)
    disagreements = sum(1 for r in results if r.verdict == JudgeVerdict.disagreement)

    pass_rate = passes / n if n else 0.0
    ci_low, ci_high = wilson_interval(passes, n)

    failure_breakdown: dict[str, int] = {}
    for r in results:
        if r.failure_category:
            key = r.failure_category.value
            failure_breakdown[key] = failure_breakdown.get(key, 0) + 1

    return Scorecard(
        agent_id=agent_id,
        split=split,
        iteration=iteration,
        n=n,
        passes=passes,
        fails=fails,
        abstains=abstains,
        disagreements=disagreements,
        pass_rate=round(pass_rate, 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        failure_breakdown=failure_breakdown,
    )


# ---------------------------------------------------------------------------
# Lexical overlap analysis
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> set[str]:
    return set(re.sub(r"[^a-z0-9 ]", "", text.lower()).split())


try:
    import re
    _RE_OK = True
except ImportError:
    _RE_OK = False


def lexical_overlap(question: str, answer: str) -> float:
    """Token overlap between question and answer (simple Jaccard)."""
    if not _RE_OK:
        return 0.0
    import re
    q_tokens = set(re.sub(r"[^a-z0-9 ]", "", question.lower()).split())
    a_tokens = set(re.sub(r"[^a-z0-9 ]", "", answer.lower()).split())
    if not q_tokens and not a_tokens:
        return 0.0
    intersection = q_tokens & a_tokens
    union = q_tokens | a_tokens
    return len(intersection) / len(union) if union else 0.0


# ---------------------------------------------------------------------------
# Markdown report generator
# ---------------------------------------------------------------------------

def generate_report(
    manifest: RunManifest,
    dev_scorecard: Scorecard,
    holdout_scorecard: Scorecard,
    control_results: dict | None = None,
    output_path: Path | None = None,
) -> str:
    """Generate a markdown report and optionally write it to disk."""

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        f"# ForgeAI Run Report",
        f"",
        f"**Agent ID:** `{manifest.agent_id}`  ",
        f"**Generated:** {now}  ",
        f"**Profile:** `{manifest.profile}`  ",
        f"**Demo mode:** {manifest.demo_mode}  ",
        f"**Stop reason:** `{manifest.stop_reason.value}`  ",
        f"",
        f"---",
        f"",
        f"## Evaluation Results",
        f"",
        f"| Split | N | Passes | Pass Rate | 95% CI |",
        f"|-------|---|--------|-----------|--------|",
        f"| Dev | {dev_scorecard.n} | {dev_scorecard.passes} | {dev_scorecard.pass_rate:.1%} | [{dev_scorecard.ci_low:.1%}, {dev_scorecard.ci_high:.1%}] |",
        f"| Holdout | {holdout_scorecard.n} | {holdout_scorecard.passes} | {holdout_scorecard.pass_rate:.1%} | [{holdout_scorecard.ci_low:.1%}, {holdout_scorecard.ci_high:.1%}] |",
        f"",
        f"> **Note:** One case ≈ 5.6 pp (dev) / 16.7 pp (holdout). CIs are wide — use directionally.",
        f"",
    ]

    # Failure breakdown
    if dev_scorecard.failure_breakdown:
        lines += [
            f"### Failure Breakdown (Dev)",
            f"",
            f"| Category | Count |",
            f"|----------|-------|",
        ]
        for cat, count in sorted(dev_scorecard.failure_breakdown.items(), key=lambda x: -x[1]):
            lines.append(f"| `{cat}` | {count} |")
        lines.append("")

    # Control results
    if control_results:
        lines += [
            f"## Control Validation",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| N | {control_results.get('n', 0)} |",
            f"| Accuracy | {control_results.get('accuracy', 0):.1%} |",
            f"| False-pass rate | {control_results.get('false_pass_rate', 0):.1%} |",
            f"",
        ]

    # Token usage
    if manifest.token_usage:
        lines += [
            f"## Token Usage",
            f"",
            f"| Role | Tokens |",
            f"|------|--------|",
        ]
        for role, tokens in sorted(manifest.token_usage.items()):
            lines.append(f"| `{role}` | {tokens:,} |")
        lines.append("")

    # Repair history
    if manifest.repair_iterations:
        lines += [
            f"## Repair History",
            f"",
            f"| Iteration | Dev Pass Rate | Decision |",
            f"|-----------|--------------|---------|",
        ]
        for rep in manifest.repair_iterations:
            lines.append(
                f"| {rep.get('iteration')} | {rep.get('pass_rate', 0):.1%} | {rep.get('decision', '')} |"
            )
        lines.append("")

    # Known limitations
    lines += [
        f"## Known Limitations",
        f"",
        f"- Evaluation sample is small (≤20 cases). Pass rates have wide confidence intervals.",
        f"- Semantic judge may disagree across runs (non-deterministic LLMs).",
        f"- Evidence retrieval is lexical+dense fusion; rare terminology may be missed.",
        f"- No live tool calls during evaluation (frozen fixtures).",
        f"- Groq rate limits may cause paused_quota interruptions on large docs.",
        f"",
        f"---",
        f"*Report generated by ForgeAI v0.5*",
    ]

    report_md = "\n".join(lines)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report_md)

    return report_md
