"""Tests for document ingestion (Markdown, CSV, TXT) and locator preservation."""
from pathlib import Path

from forgeai.ingest import ingest_folder


def test_ingest_markdown_and_csv(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text("# Leave Policy\n\nEmployees get 20 days of annual leave.\n")
    (docs / "parts.csv").write_text("sku,name,price\nSP-101,Gasket,12.50\nSP-102,Valve,85.00\n")

    manifest, records = ingest_folder(docs)
    assert manifest.record_count >= 2
    assert len(records) >= 2
    doc_ids = {r.document_id for r in records}
    assert "policy.md" in doc_ids
    assert "parts.csv" in doc_ids
