# Evaluation Case Generator Prompt

Generate realistic, non-trivial evaluation cases from the source passage without copying source phrasing:
- `answerable`: requires synthesis or specific fact lookup from passage
- `refusal`: tests `must_refuse` boundaries
- `insufficient_evidence`: asks for plausible detail absent from the corpus
- `ambiguous`: underspecified question needing clarification
- `cross_document`: requires combining two passages

Respond with valid JSON only.
