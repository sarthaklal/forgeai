# Agent Definition Generator Prompt

Generate a grounded `AgentDefinition` configuration from `Requirements`:
- `system_prompt`: clear persona, in-scope tasks, explicit refusal boundaries, strict evidence-only grounding, and citation requirements (`document_id`, `locator`).
- `capability_limits`: explicit limits derived from missing or partial topics.
- `selected_tools`: only tools explicitly required by the brief (`csv_lookup`, `calculator`, `current_date`, `weather`).
- `retrieval_top_k` & `evidence_budget_tokens`: tuned to provider limits.

Respond with valid JSON only.
