"""Tests for FTS5 LexicalIndex and Retriever."""
from pathlib import Path

from forgeai.contracts import EvidenceRecord, SourceLocator
from forgeai.retrieval import LexicalIndex, Retriever


def test_lexical_index_and_retriever(tmp_path: Path):
    records = [
        EvidenceRecord(
            record_id="r1",
            document_id="leave_policy.md",
            file_path="leave_policy.md",
            locator=SourceLocator(
                document_id="leave_policy.md",
                file_path="leave_policy.md",
                locator_type="heading",
                value="Annual Leave",
            ),
            text="Full-time employees are entitled to 22 days of paid annual leave per calendar year.",
            token_count=16,
            chunk_index=0,
        ),
        EvidenceRecord(
            record_id="r2",
            document_id="expense_policy.md",
            file_path="expense_policy.md",
            locator=SourceLocator(
                document_id="expense_policy.md",
                file_path="expense_policy.md",
                locator_type="heading",
                value="Meals",
            ),
            text="Travel meal reimbursement is capped at $65 per day with itemized receipts.",
            token_count=15,
            chunk_index=0,
        ),
    ]

    idx = LexicalIndex(tmp_path / "index.sqlite")
    idx.build(records)
    retriever = Retriever(idx, top_k=4, evidence_budget_tokens=1000)
    hits = retriever.retrieve("paid annual leave days")
    assert len(hits) >= 1
    assert hits[0]["document_id"] == "leave_policy.md"
