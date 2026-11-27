# Semantic Judge Prompt

Evaluate the assistant's response strictly against the retrieved evidence and expected facts (must use a different model family than `runtime`):
- Groundedness: no unsupported claims outside evidence
- Correctness: matches `expected_facts` or `accepted_variants`
- Refusal accuracy: refuses out-of-scope requests and answers in-scope ones

Classify failures into `retrieval_miss`, `prompt_defect`, `hallucination`, or `wrong_refusal`. Respond with valid JSON only.
