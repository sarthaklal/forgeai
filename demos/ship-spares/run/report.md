# ForgeAI Run Report

**Run ID:** `run-fce349bc`  
**Agent ID:** `agent-28bc8feb`  
**Generated:** 2026-11-28 18:11 UTC  
**Profile:** `groq` (`openai/gpt-oss-120b` runtime / `qwen/qwen3.8-27b` judge)  
**Demo mode:** True  
**Stop status:** `gate_passed`  
**Wall time:** 75.6s  

---

## Evaluation Scorecard

| Split | Passed / Total | Pass Rate | 95% Wilson CI |
|-------|----------------|-----------|---------------|
| Development | 0 / 14 | 0.0% | [0.0%, 21.5%] |
| Holdout | 0 / 6 | 0.0% | [0.0%, 39.0%] |

> **Note:** One case = 5.6pp (dev, n=18) / 16.7pp (holdout, n=6). Confidence intervals are wide — interpret directionally.

- **Unsupported claims:** 0
- **Wrong refusals:** 0
- **Judge abstentions / disagreements:** 0 / 0
- **Mean latency:** 0.06s
- **Retrieval Hit@K:** 100.0%

### Category Breakdown (Development)

| Category | Passed / Total | Rate | 95% Wilson CI |
|----------|----------------|------|---------------|
| `ambiguous` | 0 / 3 | 0.0% | [0.0%, 56.1%] |
| `answerable` | 0 / 5 | 0.0% | [0.0%, 43.5%] |
| `cross_document` | 0 / 3 | 0.0% | [0.0%, 56.1%] |
| `refusal` | 0 / 3 | 0.0% | [0.0%, 56.1%] |

## Control Cases

- **Total:** 6
- **Accuracy:** 0.0%
- **False-pass rate:** 0.0%

## Lexical Overlap Distribution

| Type | Mean Overlap | Max Overlap | Count |
|------|--------------|-------------|-------|
| `development` | 0.093 | 0.191 | - |

## Repair Iterations

| Iter | Category | Before | After | Decision |
|------|----------|--------|-------|----------|
| 1 | `prompt_defect` | 0 | 0 | `rolled_back` |

## Known Limitations

- Small samples: with 18 development and 6 holdout cases, rates are coarse.
- Judge noise: a small local judge can be wrong on grounding and correctness.
- Generated-eval bias: cases mined from the same corpus may be easier than real questions.
- Model scale: local 3B-8B models may fail structured output or follow instructions inconsistently.
- Scope: English text PDFs, UTF-8 CSV, Markdown, and plain text only. Image-only PDFs excluded.
- Runtime: reported timings come from one machine and one model configuration.
