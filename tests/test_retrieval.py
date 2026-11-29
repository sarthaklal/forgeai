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


def test_long_multi_identifier_query_boosts_skus(tmp_path: Path):
    records = [
        EvidenceRecord(
            record_id="r_terms",
            document_id="terms.md",
            file_path="terms.md",
            locator=SourceLocator(document_id="terms.md", file_path="terms.md", locator_type="heading", value="Terms"),
            text="Volume discount applies to standard orders exceeding $5000 USD total cost.",
            token_count=12,
            chunk_index=0,
        ),
        EvidenceRecord(
            record_id="r_104",
            document_id="catalogue.csv",
            file_path="catalogue.csv",
            locator=SourceLocator(document_id="catalogue.csv", file_path="catalogue.csv", locator_type="row", value=5),
            text="sku: SP-104 | part_name: Turbocharger Bearing | unit_price_usd: 1250.00",
            token_count=12,
            chunk_index=0,
        ),
        EvidenceRecord(
            record_id="r_105",
            document_id="catalogue.csv",
            file_path="catalogue.csv",
            locator=SourceLocator(document_id="catalogue.csv", file_path="catalogue.csv", locator_type="row", value=6),
            text="sku: SP-105 | part_name: Bilge Filter | unit_price_usd: 64.00 | moq: 5",
            token_count=14,
            chunk_index=0,
        ),
    ]
    idx = LexicalIndex(tmp_path / "index.sqlite")
    idx.build(records)
    retriever = Retriever(idx, top_k=6, evidence_budget_tokens=1000)
    q = "Please quote me the total cost including volume discount if I decide to order 4 SP-104 compared to 1 SP-105"
    hits = retriever.retrieve(q)
    hit_ids = {h["record_id"] for h in hits}
    assert "r_104" in hit_ids
    assert "r_105" in hit_ids
    assert "r_terms" in hit_ids


def test_buried_question_at_end_and_no_hyphen_sku(tmp_path: Path):
    records = [
        EvidenceRecord(
            record_id="r_leave",
            document_id="leave.md",
            file_path="leave.md",
            locator=SourceLocator(document_id="leave.md", file_path="leave.md", locator_type="heading", value="Parental"),
            text="Primary caregivers get 16 weeks of paid parental leave after 6 months.",
            token_count=12,
            chunk_index=0,
        ),
        EvidenceRecord(
            record_id="r_sku",
            document_id="catalogue.csv",
            file_path="catalogue.csv",
            locator=SourceLocator(document_id="catalogue.csv", file_path="catalogue.csv", locator_type="row", value=5),
            text="sku: SP-104 | part_name: Turbocharger Bearing | unit_price_usd: 1250.00",
            token_count=12,
            chunk_index=0,
        ),
    ]
    idx = LexicalIndex(tmp_path / "index.sqlite")
    idx.build(records)
    retriever = Retriever(idx, top_k=4, evidence_budget_tokens=1000)

    long_q = ("padding filler irrelevant words extra details " * 30) + " what about primary caregivers paid parental leave?"
    hits = retriever.retrieve(long_q)
    assert any(h["record_id"] == "r_leave" for h in hits)

    sku_hits = retriever.retrieve("sp104 price")
    assert any(h["record_id"] == "r_sku" for h in sku_hits)
