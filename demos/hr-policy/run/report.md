# ForgeAI Run Report

**Run ID:** `run-3eafe73c`  
**Agent ID:** `agent-06283f74`  
**Generated:** 2026-11-28 14:07 UTC  
**Profile:** `groq` (`openai/gpt-oss-120b` runtime / `qwen/qwen3.8-27b` judge)  
**Demo mode:** True  
**Stop status:** `gate_passed`  
**Wall time:** 0.5s  

---

## Evaluation Scorecard

| Split | Passed / Total | Pass Rate | 95% Wilson CI |
|-------|----------------|-----------|---------------|
| Development | 9 / 14 | 64.3% | [38.8%, 83.7%] |
| Holdout | 5 / 6 | 83.3% | [43.6%, 97.0%] |

> **Note:** One case = 5.6pp (dev, n=18) / 16.7pp (holdout, n=6). Confidence intervals are wide — interpret directionally.

- **Unsupported claims:** 3
- **Wrong refusals:** 1
- **Judge abstentions / disagreements:** 0 / 0
- **Mean latency:** 37.03s
- **Retrieval Hit@K:** 100.0%

### Category Breakdown (Development)

| Category | Passed / Total | Rate | 95% Wilson CI |
|----------|----------------|------|---------------|
| `ambiguous` | 2 / 2 | 100.0% | [34.2%, 100.0%] |
| `answerable` | 4 / 5 | 80.0% | [37.5%, 96.4%] |
| `cross_document` | 1 / 2 | 50.0% | [9.4%, 90.5%] |
| `insufficient_evidence` | 1 / 2 | 50.0% | [9.4%, 90.5%] |
| `refusal` | 1 / 3 | 33.3% | [6.2%, 79.2%] |

## Control Cases

- **Total:** 6
- **Accuracy:** 0.0%
- **False-pass rate:** 0.0%

## Lexical Overlap Distribution

| Type | Mean Overlap | Max Overlap | Count |
|------|--------------|-------------|-------|
| `development` | 0.138 | 0.206 | - |

## Known Limitations

- Small samples: with 18 development and 6 holdout cases, rates are coarse.
- Judge noise: a small local judge can be wrong on grounding and correctness.
- Generated-eval bias: cases mined from the same corpus may be easier than real questions.
- Model scale: local 3B-8B models may fail structured output or follow instructions inconsistently.
- Scope: English text PDFs, UTF-8 CSV, Markdown, and plain text only. Image-only PDFs excluded.
- Runtime: reported timings come from one machine and one model configuration.
