"""ForgeAI optimization – critic, patch, and noise-aware rollback loop."""
from __future__ import annotations

import difflib
import json
import time
from typing import Callable

from pydantic import BaseModel

from forgeai.contracts import (
    AgentDefinition,
    CaseResult,
    FailureCategory,
    JudgeVerdict,
    PatchRecord,
    PromotionDecision,
    Scorecard,
)
from forgeai.llm import LLMClient, SchemaValidationError


class CriticPatchOutput(BaseModel):
    root_cause_summary: str
    primary_category: str = "prompt_defect"
    patch_instructions: str = ""
    patched_system_prompt: str


CRITIC_PROMPT = """\
You are ForgeAI's prompt critic and repair engineer.

CURRENT SYSTEM PROMPT:
{system_prompt}

FAILING CASES (sample):
{failures_json}

Analyze the root causes and produce a targeted patch to the system prompt.
Return JSON only:
{{
  "root_cause_summary": "concise diagnosis",
  "primary_category": "retrieval_miss" | "prompt_defect" | "hallucination" | "wrong_refusal",
  "patch_instructions": "what changed and why",
  "patched_system_prompt": "complete updated system prompt"
}}
"""


def _format_failures(results: list[CaseResult], max_cases: int = 5) -> str:
    failing = [r for r in results if r.verdict != JudgeVerdict.pass_][:max_cases]
    items = []
    for r in failing:
        items.append({
            "case_id": r.case_id,
            "verdict": r.verdict.value,
            "failure_category": r.failure_category.value if r.failure_category else None,
            "dimensions": [d.model_dump() for d in r.dimensions if not d.passed],
        })
    return json.dumps(items, indent=2)


def run_critic(
    agent_def: AgentDefinition,
    dev_results: list[CaseResult],
    critic_llm: LLMClient,
) -> CriticPatchOutput:
    prompt = CRITIC_PROMPT.format(
        system_prompt=agent_def.system_prompt,
        failures_json=_format_failures(dev_results),
    )
    out, _ = critic_llm.generate_structured(prompt, CriticPatchOutput, role="critic")
    return out


def apply_patch(
    agent_def: AgentDefinition,
    patch_out: CriticPatchOutput,
) -> tuple[AgentDefinition, str]:
    old_prompt = agent_def.system_prompt
    new_prompt = patch_out.patched_system_prompt or old_prompt
    diff = "\n".join(
        difflib.unified_diff(
            old_prompt.splitlines(),
            new_prompt.splitlines(),
            fromfile="before",
            tofile="after",
            lineterm="",
        )
    )
    patched = agent_def.model_copy(update={"system_prompt": new_prompt})
    patched.compute_hashes()
    return patched, diff


def evaluate_promotion(
    before_results: list[CaseResult],
    after_results: list[CaseResult],
    primary_category: FailureCategory,
) -> PromotionDecision:
    """Noise-aware promotion rule (plan-5.md §6):
    - Promote if net pass gain >= 2 OR (fixes critical failure with >= 1 gain and 0 critical regressions)
    - Rollback if net pass gain <= 0 or regression occurs
    - Inconclusive if gain == 1 without critical fix
    """
    before_passes = sum(1 for r in before_results if r.verdict == JudgeVerdict.pass_)
    after_passes = sum(1 for r in after_results if r.verdict == JudgeVerdict.pass_)
    net_gain = after_passes - before_passes

    before_crit = sum(
        1 for r in before_results
        if r.failure_category in (FailureCategory.hallucination, FailureCategory.wrong_refusal)
    )
    after_crit = sum(
        1 for r in after_results
        if r.failure_category in (FailureCategory.hallucination, FailureCategory.wrong_refusal)
    )
    crit_regressions = max(0, after_crit - before_crit)

    if crit_regressions > 0 or net_gain <= 0:
        return PromotionDecision.rolled_back
    if net_gain >= 2:
        return PromotionDecision.promoted
    is_critical_fix = primary_category in (FailureCategory.hallucination, FailureCategory.wrong_refusal)
    if is_critical_fix and after_crit < before_crit:
        return PromotionDecision.promoted
    return PromotionDecision.inconclusive


def run_repair_loop(
    agent_def: AgentDefinition,
    dev_results: list[CaseResult],
    re_eval_fn: Callable[[AgentDefinition], tuple[list[CaseResult], Scorecard]],
    critic_llm: LLMClient,
    *,
    max_iterations: int = 3,
) -> tuple[AgentDefinition, list[CaseResult], list[PatchRecord]]:
    """Run bounded critic-patch-rollback loop."""
    best_agent = agent_def
    best_results = dev_results
    patches: list[PatchRecord] = []

    for i in range(1, max_iterations + 1):
        before_passes = sum(1 for r in best_results if r.verdict == JudgeVerdict.pass_)
        if len(best_results) > 0 and before_passes / len(best_results) >= 0.9:
            break
        if all(r.verdict == JudgeVerdict.pass_ for r in best_results):
            break

        t0 = time.perf_counter()
        try:
            patch_out = run_critic(best_agent, best_results, critic_llm)
        except SchemaValidationError:
            break

        try:
            cat = FailureCategory(patch_out.primary_category)
        except ValueError:
            cat = FailureCategory.prompt_defect

        patched_agent, diff = apply_patch(best_agent, patch_out)
        new_results, _ = re_eval_fn(patched_agent)
        after_passes = sum(1 for r in new_results if r.verdict == JudgeVerdict.pass_)
        decision = evaluate_promotion(best_results, new_results, cat)

        patches.append(
            PatchRecord(
                iteration=i,
                failure_cluster=patch_out.root_cause_summary,
                failure_category=cat,
                diff=diff[:1000],
                before_pass_count=before_passes,
                after_pass_count=after_passes,
                decision=decision,
                time_s=round(time.perf_counter() - t0, 2),
            )
        )

        if decision == PromotionDecision.promoted:
            best_agent = patched_agent
            best_results = new_results
        elif decision == PromotionDecision.rolled_back:
            break

    return best_agent, best_results, patches
