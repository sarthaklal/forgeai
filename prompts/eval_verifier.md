# Evaluation Case Verifier Prompt

Independently verify a generated evaluation case against the source evidence (must use a different model family than `eval_gen`):
1. Is the expected status (`answered`, `refused`, `insufficient_evidence`, `clarification_needed`) justified?
2. Are all `expected_facts` directly supported by the source evidence?
3. Would a real user phrase the question naturally?
4. Is the case non-trivial?

Return `{"valid": true/false, "reason": "..."}`.
