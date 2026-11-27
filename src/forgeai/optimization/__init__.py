"""ForgeAI optimization – critic, patch, rollback loop."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from ..contracts import (
    CaseResult,
    JudgeVerdict,
    FailureCategory,
    PromotionDecision,
    PatchRecord,
    Scorecard,
    AgentDefinition,
)

if TYPE_CHECKING:
    from ..llm.router import ModelRouter


# ---------------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------------

CRITIC_SYSTEM = """\
You are a prompt engineer reviewing failures from an AI assistant.
Analyze the failure cases and produce a targeted patch to the system prompt.
Return ONLY valid JSON.
"""

CRITIC_USER_TEMPLATE = """\
=== CURRENT SYSTEM PROMPT ===
{system_prompt}

=== FAILURES (sample) ===
{failures_json}

=== SCHEMA ===
{{
  "root_cause_summary": "<string>",
  "primary_category": "retrieval_miss|prompt_defect|hallucination|wrong_refusal|operational",
  "patch_instructions": "<string – what to change in the system prompt>",
  "patched_system_prompt": "<full updated system prompt>"
}}

Analyze the failures. If retrieval_miss, suggest prompt changes to handle missing evidence gracefully.
If prompt_defect, fix unclear instructions. If hallucination, add grounding constraints.
If wrong_refusal, clarify what the agent SHOULD answer.
"""

PATCH_SYSTEM = """\
You are a prompt engineer. Apply the specified patch to produce an improved system prompt.
Return ONLY valid JSON.
"""


def _categorize_failures(results: list[CaseResult]) -> dict[str, int]:
    cats: dict[str, int] = {}
    for r in results:
        if r.failure_category:
            k = r.failure_category.value
            cats[k] = cats.get(k, 0) + 1
    return cats


def _format_failures(results: list[CaseResult], max_cases: int = 5) -> str:
    failures = [r for r in results if r.verdict == JudgeVerdict.fail][:max_cases]
    items = []
    for f in failures:
        items.append({
            "case_id": f.case_id,
            "reasoning": f.reasoning,
            "failure_category": f.failure_category.value if f.failure_category else None,
            "gate_failures": f.gate_failures,
        })
    return json.dumps(items, indent=2)


# ---------------------------------------------------------------------------
# Critic + patch
# ---------------------------------------------------------------------------

def run_critic(
    agent_def: AgentDefinition,
    dev_results: list[CaseResult],
    router: "ModelRouter",
) -> dict:
    """Run critic to analyze failures and produce a patch plan."""
    failures_json = _format_failures(dev_results)
    messages = [
        {"role": "system", "content": CRITIC_SYSTEM},
        {
            "role": "user",
            "content": CRITIC_USER_TEMPLATE.format(
                system_prompt=agent_def.system_prompt,
                failures_json=failures_json,
            ),
        },
    ]
    raw = router.complete("critic", messages)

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


def apply_patch(
    agent_def: AgentDefinition,
    patch_data: dict,
    iteration: int,
) -> tuple[AgentDefinition, PatchRecord]:
    """Apply the patch to produce a new AgentDefinition and record it."""
    new_prompt = patch_data.get("patched_system_prompt", agent_def.system_prompt)
    old_prompt = agent_def.system_prompt

    patched = agent_def.model_copy(update={"system_prompt": new_prompt})

    record = PatchRecord(
        iteration=iteration,
        root_cause_summary=patch_data.get("root_cause_summary", ""),
        primary_category=FailureCategory(
            patch_data.get("primary_category", "prompt_defect")
        ),
        patch_instructions=patch_data.get("patch_instructions", ""),
        prompt_before=old_prompt,
        prompt_after=new_prompt,
    )

    return patched, record


# ---------------------------------------------------------------------------
# Noise-aware promotion
# ---------------------------------------------------------------------------

def evaluate_promotion(
    before_scorecard: Scorecard,
    after_scorecard: Scorecard,
    patch_record: PatchRecord,
) -> PromotionDecision:
    """Decide whether to promote, rollback, or mark inconclusive.

    Rules (from plan-5.md §6):
    - Promote if: net pass gain >= 2 OR (fixes critical failure AND no regression)
    - Rollback if: net pass delta <= -1 OR inconclusive after max iterations
    - Inconclusive if: net pass gain == 1 and no critical fix
    """
    net_gain = after_scorecard.passes - before_scorecard.passes
    is_critical = patch_record.primary_category in (
        FailureCategory.hallucination,
        FailureCategory.wrong_refusal,
    )
    has_regression = after_scorecard.fails > before_scorecard.fails

    if net_gain >= 2:
        return PromotionDecision.promoted
    if is_critical and net_gain >= 1 and not has_regression:
        return PromotionDecision.promoted
    if net_gain <= -1 or (net_gain == 0 and not is_critical):
        return PromotionDecision.rolled_back
    return PromotionDecision.inconclusive


# ---------------------------------------------------------------------------
# Full repair loop
# ---------------------------------------------------------------------------

def run_repair_loop(
    agent_def: AgentDefinition,
    dev_results: list[CaseResult],
    re_eval_fn,  # callable(agent_def) -> (list[CaseResult], Scorecard)
    router: "ModelRouter",
    max_iterations: int = 3,
    start_scorecard: Scorecard | None = None,
) -> tuple[AgentDefinition, list[PatchRecord], list[dict]]:
    """Run the critic-patch-rollback loop.

    Returns (best_agent_def, patch_records, iteration_history).
    """
    best_agent = agent_def
    best_results = dev_results
    patch_records: list[PatchRecord] = []
    history: list[dict] = []

    # Build initial scorecard if not provided
    if start_scorecard is None:
        from ..reporting import build_scorecard
        current_scorecard = build_scorecard(dev_results, split="dev")
    else:
        current_scorecard = start_scorecard

    for i in range(1, max_iterations + 1):
        # Check if already passing well
        if current_scorecard.pass_rate >= 0.9:
            break

        failing = [r for r in best_results if r.verdict == JudgeVerdict.fail]
        if not failing:
            break

        # Run critic
        patch_data = run_critic(best_agent, best_results, router)
        patched_agent, record = apply_patch(best_agent, patch_data, iteration=i)
        patch_records.append(record)

        # Re-evaluate
        new_results, new_scorecard = re_eval_fn(patched_agent)

        # Decide
        decision = evaluate_promotion(current_scorecard, new_scorecard, record)

        history.append({
            "iteration": i,
            "pass_rate": new_scorecard.pass_rate,
            "decision": decision.value,
            "net_gain": new_scorecard.passes - current_scorecard.passes,
        })

        if decision == PromotionDecision.promoted:
            best_agent = patched_agent
            best_results = new_results
            current_scorecard = new_scorecard
        elif decision == PromotionDecision.rolled_back:
            break
        # inconclusive: continue loop but don't promote

    return best_agent, patch_records, history
