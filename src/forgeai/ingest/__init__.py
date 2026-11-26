"""ForgeAI ingest package – parse source documents into EvidenceRecords."""
from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterator

from forgeai.contracts import EvidenceRecord, IngestionManifest, SourceLocator

# Try pypdf; fall back gracefully
try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

SUPPORTED_SUFFIXES = {".pdf", ".csv", ".md", ".txt"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _doc_id(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", str(rel))
    return safe


def _naive_token_count(text: str) -> int:
    """Very rough whitespace-based estimate (no tokenizer dependency at ingest)."""
    return max(1, len(text.split()))


def _split_chunks(
    text: str,
    doc_id: str,
    file_path: str,
    locator: SourceLocator,
    chunk_size: int = 180,
    overlap: int = 30,
) -> list[EvidenceRecord]:
    words = text.split()
    records: list[EvidenceRecord] = []
    step = max(1, chunk_size - overlap)
    idx = 0
    chunk_index = 0
    while idx < len(words):
        chunk_words = words[idx: idx + chunk_size]
        chunk_text = " ".join(chunk_words)
        records.append(
            EvidenceRecord(
                record_id=f"{doc_id}::{locator.locator_type}:{locator.value}::{chunk_index}",
                document_id=doc_id,
                file_path=file_path,
                locator=locator,
                text=chunk_text,
                token_count=_naive_token_count(chunk_text),
                chunk_index=chunk_index,
            )
        )
        idx += step
        chunk_index += 1
    return records


# ---------------------------------------------------------------------------
# Per-format parsers
# ---------------------------------------------------------------------------

def parse_pdf(path: Path, root: Path) -> tuple[list[EvidenceRecord], list[str]]:
    warnings: list[str] = []
    if not HAS_PYPDF:
        return [], [f"pypdf not installed; skipping {path.name}"]

    doc_id = _doc_id(path, root)
    records: list[EvidenceRecord] = []
    try:
        reader = PdfReader(str(path))
    except Exception as e:
        return [], [f"Could not open PDF {path.name}: {e}"]

    has_text = False
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if not text:
            continue
        has_text = True
        locator = SourceLocator(
            document_id=doc_id,
            file_path=str(path),
            locator_type="page",
            value=page_num,
        )
        records.extend(_split_chunks(text, doc_id, str(path), locator))

    if not has_text:
        warnings.append(
            f"{path.name}: no extractable text (image-only PDF?). Excluded from corpus."
        )
        return [], warnings

    return records, warnings


def parse_csv(path: Path, root: Path) -> tuple[list[EvidenceRecord], list[str]]:
    warnings: list[str] = []
    doc_id = _doc_id(path, root)
    records: list[EvidenceRecord] = []
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return [], [f"{path.name}: empty CSV"]
            headers = list(reader.fieldnames)
            for row_idx, row in enumerate(reader, start=2):
                # Represent each row as "key: value | key: value …"
                text = " | ".join(
                    f"{k}: {v}" for k, v in row.items() if v and v.strip()
                )
                if not text.strip():
                    continue
                locator = SourceLocator(
                    document_id=doc_id,
                    file_path=str(path),
                    locator_type="row",
                    value=row_idx,
                )
                # CSV rows are kept intact (no sub-chunking) unless very long
                if _naive_token_count(text) > 300:
                    records.extend(_split_chunks(text, doc_id, str(path), locator))
                else:
                    records.append(
                        EvidenceRecord(
                            record_id=f"{doc_id}::row:{row_idx}::0",
                            document_id=doc_id,
                            file_path=str(path),
                            locator=locator,
                            text=text,
                            token_count=_naive_token_count(text),
                            chunk_index=0,
                        )
                    )
    except Exception as e:
        return [], [f"Could not read CSV {path.name}: {e}"]
    return records, warnings


def parse_markdown(path: Path, root: Path) -> tuple[list[EvidenceRecord], list[str]]:
    doc_id = _doc_id(path, root)
    records: list[EvidenceRecord] = []
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as e:
        return [], [f"Could not read {path.name}: {e}"]

    # Split on headings
    sections = re.split(r"(\n#{1,6} [^\n]+)", raw)
    current_heading = "(preamble)"
    line_no = 1
    for part in sections:
        part_stripped = part.strip()
        if not part_stripped:
            line_no += part.count("\n")
            continue
        if re.match(r"^#{1,6} ", part_stripped):
            current_heading = part_stripped.lstrip("#").strip()
            line_no += part.count("\n")
            continue
        locator = SourceLocator(
            document_id=doc_id,
            file_path=str(path),
            locator_type="heading",
            value=current_heading[:80],
        )
        records.extend(_split_chunks(part_stripped, doc_id, str(path), locator))
        line_no += part.count("\n")
    return records, []


def parse_text(path: Path, root: Path) -> tuple[list[EvidenceRecord], list[str]]:
    doc_id = _doc_id(path, root)
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as e:
        return [], [f"Could not read {path.name}: {e}"]

    locator = SourceLocator(
        document_id=doc_id,
        file_path=str(path),
        locator_type="line",
        value=1,
    )
    records = _split_chunks(raw.strip(), doc_id, str(path), locator)
    return records, []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_folder(
    folder: Path,
    *,
    chunk_size: int = 180,
    overlap: int = 30,
) -> tuple[IngestionManifest, list[EvidenceRecord]]:
    """
    Walk `folder`, parse all supported files, and return
    (manifest, list_of_evidence_records).
    """
    folder = folder.resolve()
    all_records: list[EvidenceRecord] = []
    file_entries: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    source_hashes: list[str] = []

    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            try:
                resolved = path.resolve()
                if not str(resolved).startswith(str(folder)):
                    excluded.append({"path": str(path), "reason": "symlink outside root"})
                    continue
            except Exception:
                excluded.append({"path": str(path), "reason": "broken symlink"})
                continue
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            excluded.append({"path": str(path), "reason": f"unsupported type {suffix}"})
            continue

        fhash = _file_hash(path)
        source_hashes.append(fhash)
        dispatch = {
            ".pdf": parse_pdf,
            ".csv": parse_csv,
            ".md": parse_markdown,
            ".txt": parse_text,
        }
        records, warnings = dispatch[suffix](path, folder)
        all_records.extend(records)
        file_entries.append(
            {
                "path": str(path.relative_to(folder)),
                "doc_id": _doc_id(path, folder),
                "hash": fhash,
                "record_count": len(records),
                "parser_warnings": warnings,
            }
        )

    corpus_digest = hashlib.sha256(
        "|".join(sorted(source_hashes)).encode()
    ).hexdigest()[:16]

    manifest = IngestionManifest(
        corpus_id=f"corpus-{corpus_digest}",
        source_digest=corpus_digest,
        files=file_entries,
        excluded_files=excluded,
        record_count=len(all_records),
        chunk_size_tokens=chunk_size,
        chunk_overlap_tokens=overlap,
    )
    return manifest, all_records
