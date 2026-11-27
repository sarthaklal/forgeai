"""Quota ledger – persisted daily token accounting per provider+model+UTC-day."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


class QuotaLedger:
    """
    Thread-safe SQLite-backed ledger that tracks token usage per
    (provider, model, UTC date) and enforces configured daily limits.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        return self._conn

    def _ensure_schema(self) -> None:
        db_path = self.db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS usage (
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    utc_date TEXT NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    reasoning_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    request_count INTEGER DEFAULT 0,
                    PRIMARY KEY (provider, model, utc_date)
                )
                """
            )
            conn.commit()

    def _today(self) -> str:
        return datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")

    def record(
        self,
        provider: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> None:
        total = prompt_tokens + completion_tokens
        today = self._today()
        with self._lock:
            conn = self._connect()
            conn.execute(
                """
                INSERT INTO usage (provider, model, utc_date,
                    prompt_tokens, completion_tokens, reasoning_tokens, total_tokens, request_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                ON CONFLICT(provider, model, utc_date) DO UPDATE SET
                    prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                    completion_tokens = completion_tokens + excluded.completion_tokens,
                    reasoning_tokens = reasoning_tokens + excluded.reasoning_tokens,
                    total_tokens = total_tokens + excluded.total_tokens,
                    request_count = request_count + 1
                """,
                (provider, model, today, prompt_tokens, completion_tokens, reasoning_tokens, total),
            )
            conn.commit()

    def today_usage(self, provider: str, model: str) -> dict[str, int]:
        today = self._today()
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT prompt_tokens, completion_tokens, reasoning_tokens, total_tokens, request_count "
                "FROM usage WHERE provider=? AND model=? AND utc_date=?",
                (provider, model, today),
            ).fetchone()
        if not row:
            return {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                    "total_tokens": 0, "request_count": 0}
        return {
            "prompt_tokens": row[0],
            "completion_tokens": row[1],
            "reasoning_tokens": row[2],
            "total_tokens": row[3],
            "request_count": row[4],
        }

    def would_exceed(
        self,
        provider: str,
        model: str,
        estimated_tokens: int,
        daily_token_limit: int,
        daily_request_limit: int = 999999,
    ) -> bool:
        usage = self.today_usage(provider, model)
        return (
            usage["total_tokens"] + estimated_tokens > daily_token_limit
            or usage["request_count"] + 1 > daily_request_limit
        )

    def all_usage(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                "SELECT provider, model, utc_date, prompt_tokens, completion_tokens, "
                "reasoning_tokens, total_tokens, request_count FROM usage ORDER BY utc_date DESC"
            ).fetchall()
        return [
            {
                "provider": r[0], "model": r[1], "utc_date": r[2],
                "prompt_tokens": r[3], "completion_tokens": r[4],
                "reasoning_tokens": r[5], "total_tokens": r[6],
                "request_count": r[7],
            }
            for r in rows
        ]

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None


class RateLimiter:
    """
    Token-bucket rate limiter for requests/min and tokens/min.
    Sleeps as needed to stay within limits (with safety margin).
    """

    def __init__(
        self,
        requests_per_min: int = 30,
        tokens_per_min: int = 8000,
        safety_margin: float = 0.85,
    ) -> None:
        self.requests_per_min = int(requests_per_min * safety_margin)
        self.tokens_per_min = int(tokens_per_min * safety_margin)
        self._window_start = time.monotonic()
        self._window_requests = 0
        self._window_tokens = 0
        self._lock = threading.Lock()

    def _reset_window_if_needed(self) -> None:
        now = time.monotonic()
        if now - self._window_start >= 60.0:
            self._window_start = now
            self._window_requests = 0
            self._window_tokens = 0

    def throttle(self, estimated_tokens: int = 500) -> None:
        """Block until this call fits within the rate limit window."""
        with self._lock:
            self._reset_window_if_needed()
            # Check if we'd exceed requests/min
            if self._window_requests >= self.requests_per_min:
                wait = 60.0 - (time.monotonic() - self._window_start) + 0.5
                time.sleep(max(wait, 0))
                self._reset_window_if_needed()
            # Check if we'd exceed tokens/min
            if self._window_tokens + estimated_tokens > self.tokens_per_min:
                wait = 60.0 - (time.monotonic() - self._window_start) + 0.5
                time.sleep(max(wait, 0))
                self._reset_window_if_needed()
            self._window_requests += 1
            self._window_tokens += estimated_tokens

    def record_actual(self, actual_tokens: int) -> None:
        """Update with actual token count after the call completes."""
        with self._lock:
            self._window_tokens += max(0, actual_tokens - 500)  # adjust estimate
