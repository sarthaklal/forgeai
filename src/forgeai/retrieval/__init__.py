"""ForgeAI retrieval package – SQLite FTS5 lexical index + optional dense retrieval."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from forgeai.contracts import EvidenceRecord

# Sentence-transformers import – optional (required for dense path)
try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False


# ---------------------------------------------------------------------------
# Lexical index (FTS5)
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "do", "does", "for", "from", "get", "had", "has", "have", "he", "her",
    "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
    "me", "my", "no", "not", "of", "on", "or", "our", "out", "she", "should",
    "so", "some", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "up", "us", "vs", "was", "we", "were", "what",
    "when", "where", "which", "who", "will", "with", "would", "you", "your",
})


class LexicalIndex:
    """SQLite FTS5-backed lexical search index."""

    SCHEMA_VERSION = 1

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "LexicalIndex":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def build(self, records: list[EvidenceRecord]) -> None:
        """Build or rebuild the FTS5 index from evidence records."""
        conn = self._connect()
        conn.execute("DROP TABLE IF EXISTS evidence_fts")
        conn.execute("DROP TABLE IF EXISTS evidence_meta")
        conn.execute(
            """
            CREATE VIRTUAL TABLE evidence_fts USING fts5(
                record_id UNINDEXED,
                text,
                content=evidence_meta,
                content_rowid=rowid,
                tokenize='porter unicode61'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evidence_meta (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                record_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                file_path TEXT NOT NULL,
                locator_type TEXT NOT NULL,
                locator_value TEXT NOT NULL,
                text TEXT NOT NULL,
                token_count INTEGER,
                chunk_index INTEGER,
                meta_json TEXT
            )
            """
        )
        conn.execute("DELETE FROM evidence_meta")
        rows = [
            (
                r.record_id,
                r.document_id,
                r.file_path,
                r.locator.locator_type,
                str(r.locator.value),
                r.text,
                r.token_count,
                r.chunk_index,
                json.dumps(r.locator.model_dump()),
            )
            for r in records
        ]
        conn.executemany(
            "INSERT INTO evidence_meta "
            "(record_id, document_id, file_path, locator_type, locator_value, text, "
            "token_count, chunk_index, meta_json) VALUES (?,?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.execute(
            "INSERT INTO evidence_fts(rowid, record_id, text) "
            "SELECT rowid, record_id, text FROM evidence_meta"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS index_meta "
            "(key TEXT PRIMARY KEY, value TEXT)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO index_meta VALUES ('schema_version', ?)",
            (str(self.SCHEMA_VERSION),),
        )
        conn.execute(
            "INSERT OR REPLACE INTO index_meta VALUES ('record_count', ?)",
            (str(len(records)),),
        )
        conn.commit()

    def search(self, query: str, top_k: int = 20) -> list[dict[str, Any]]:
        """Return up to top_k records ranked by FTS5 BM25."""
        import re

        conn = self._connect()
        raw_tokens = re.findall(r"[A-Za-z0-9_]+", query)
        if not raw_tokens:
            return []
        content_tokens = [t for t in raw_tokens if t.lower() not in _STOPWORDS]
        candidates = content_tokens or raw_tokens
        # Deduplicate while preserving both head and tail keywords from long queries
        seen: set[str] = set()
        unique_tokens: list[str] = []
        for t in candidates:
            tl = t.lower()
            if tl not in seen:
                seen.add(tl)
                unique_tokens.append(t)
        if len(unique_tokens) > 64:
            unique_tokens = unique_tokens[:24] + unique_tokens[-40:]
        safe_q = " OR ".join(f'"{t}"' for t in unique_tokens)
        rows = conn.execute(
            """
            SELECT m.record_id, m.document_id, m.file_path, m.locator_type,
                   m.locator_value, m.text, m.token_count, m.chunk_index,
                   m.meta_json,
                   rank AS bm25_score
            FROM evidence_fts
            JOIN evidence_meta m ON evidence_fts.rowid = m.rowid
            WHERE evidence_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (safe_q, top_k),
        ).fetchall()
        return [dict(r) for r in rows]

    def exact_lookup(self, term: str, field_hint: str = "") -> list[dict[str, Any]]:
        """Exact substring match for identifiers (SKU, codes)."""
        conn = self._connect()
        rows = conn.execute(
            "SELECT record_id, document_id, file_path, locator_type, locator_value, "
            "text, token_count, chunk_index, meta_json FROM evidence_meta "
            "WHERE text LIKE ? LIMIT 10",
            (f"%{term}%",),
        ).fetchall()
        return [dict(r) for r in rows]

    def preflight(self) -> dict[str, Any]:
        """Health-check: FTS5 available, record count, any duplicate doc IDs."""
        conn = self._connect()
        try:
            count_row = conn.execute(
                "SELECT value FROM index_meta WHERE key='record_count'"
            ).fetchone()
            count = int(count_row[0]) if count_row else 0
            dups = conn.execute(
                "SELECT document_id, COUNT(*) c FROM evidence_meta "
                "GROUP BY document_id HAVING c > 1 LIMIT 10"
            ).fetchall()
            return {
                "fts5_available": True,
                "record_count": count,
                "duplicate_doc_ids": [dict(d) for d in dups],
            }
        except sqlite3.OperationalError as e:
            return {"fts5_available": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Dense index (Sentence Transformers + NumPy cosine)
# ---------------------------------------------------------------------------

class DenseIndex:
    """In-memory dense retrieval using sentence-transformers + NumPy cosine."""

    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.cache_path = cache_path
        self._model: Optional[Any] = None
        self._embeddings: Optional[np.ndarray] = None
        self._records: list[dict[str, Any]] = []

    def _get_model(self) -> Any:
        if not HAS_ST:
            raise ImportError("sentence-transformers not installed")
        if self._model is None:
            self._model = SentenceTransformer(self.MODEL_NAME)
        return self._model

    def build(self, records: list[EvidenceRecord]) -> None:
        model = self._get_model()
        texts = [r.text for r in records]
        self._embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self._records = [
            {
                "record_id": r.record_id,
                "document_id": r.document_id,
                "file_path": r.file_path,
                "locator_type": r.locator.locator_type,
                "locator_value": str(r.locator.value),
                "text": r.text,
                "token_count": r.token_count,
                "chunk_index": r.chunk_index,
            }
            for r in records
        ]
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(self.cache_path) + ".npy", self._embeddings)
            (self.cache_path.parent / "records.json").write_text(
                json.dumps(self._records)
            )

    def load_cache(self) -> bool:
        if not self.cache_path:
            return False
        emb_path = Path(str(self.cache_path) + ".npy")
        rec_path = self.cache_path.parent / "records.json"
        if not emb_path.exists() or not rec_path.exists():
            return False
        self._embeddings = np.load(str(emb_path))
        self._records = json.loads(rec_path.read_text())
        return True

    def search(self, query: str, top_k: int = 20) -> list[dict[str, Any]]:
        if self._embeddings is None or not self._records:
            return []
        model = self._get_model()
        q_emb = model.encode([query], normalize_embeddings=True)[0]
        scores = (self._embeddings @ q_emb).tolist()
        ranked = sorted(
            zip(scores, self._records), key=lambda x: x[0], reverse=True
        )[:top_k]
        return [
            {**rec, "dense_score": score} for score, rec in ranked
        ]


# ---------------------------------------------------------------------------
# Rank fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    lexical_hits: list[dict[str, Any]],
    dense_hits: list[dict[str, Any]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Combine two ranked lists with RRF. Returns unified list by RRF score."""
    scores: dict[str, float] = {}
    sources: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(lexical_hits):
        rid = hit["record_id"]
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank + 1)
        sources[rid] = hit

    for rank, hit in enumerate(dense_hits):
        rid = hit["record_id"]
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank + 1)
        sources.setdefault(rid, hit)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{**sources[rid], "rrf_score": score} for rid, score in ranked]


# ---------------------------------------------------------------------------
# High-level retriever
# ---------------------------------------------------------------------------

class Retriever:
    """
    Unified retriever that runs lexical (and optionally dense) search
    and returns the top-K passages within an evidence token budget.
    """

    def __init__(
        self,
        lexical: LexicalIndex,
        dense: Optional[DenseIndex] = None,
        *,
        candidate_count: int = 20,
        top_k: int = 6,
        evidence_budget_tokens: int = 3200,
        use_rank_fusion: bool = False,
    ) -> None:
        self.lexical = lexical
        self.dense = dense
        self.candidate_count = candidate_count
        self.top_k = top_k
        self.evidence_budget_tokens = evidence_budget_tokens
        self.use_rank_fusion = use_rank_fusion and dense is not None

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """Return passages for the query, boosting exact identifiers and respecting token budget."""
        import re

        lex_hits = self.lexical.search(query, top_k=self.candidate_count)

        # Boost exact identifier matches (e.g. SP-104, sp104, sp 104, HR-POL-01)
        id_raw = re.findall(r"\b([A-Za-z]{1,6})[-\s]?(\d{2,6}(?:-[A-Za-z0-9]+)?)\b", query)
        id_variants: list[str] = []
        for prefix, num in id_raw:
            id_variants.append(f"{prefix.upper()}-{num}")
            id_variants.append(f"{prefix.upper()}{num}")
        exact_hits: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for ident in dict.fromkeys(id_variants):
            for hit in self.lexical.exact_lookup(ident):
                rid = hit["record_id"]
                if rid not in seen_ids:
                    seen_ids.add(rid)
                    exact_hits.append(hit)

        if self.use_rank_fusion and self.dense:
            dense_hits = self.dense.search(query, top_k=self.candidate_count)
            merged = reciprocal_rank_fusion(lex_hits, dense_hits)
        else:
            merged = lex_hits

        candidates = list(exact_hits)
        for hit in merged:
            if hit["record_id"] not in seen_ids:
                seen_ids.add(hit["record_id"])
                candidates.append(hit)

        # Apply top_k and token budget
        selected: list[dict[str, Any]] = []
        total_tokens = 0
        for hit in candidates[: self.top_k * 3]:
            tok = hit.get("token_count", 50)
            if total_tokens + tok > self.evidence_budget_tokens:
                break
            selected.append(hit)
            total_tokens += tok
            if len(selected) >= self.top_k:
                break

        return selected

    def exact_lookup(self, identifier: str) -> list[dict[str, Any]]:
        return self.lexical.exact_lookup(identifier)
