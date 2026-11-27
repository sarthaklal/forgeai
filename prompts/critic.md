# Prompt Critic Prompt

Analyze failing evaluation cases and identify the primary root cause (`retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`).
Propose a minimal, targeted edit to the system prompt that fixes the failure cluster without introducing regressions or overfitting to specific test wording.

Respond with valid JSON only.
