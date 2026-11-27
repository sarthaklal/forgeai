"""Tests for QuotaLedger and RateLimiter."""
from pathlib import Path
import pytest

from forgeai.llm.base import QuotaExhaustedError
from forgeai.llm.quota import QuotaLedger, RateLimiter


def test_quota_ledger_records_and_enforces_limit(tmp_path: Path):
    db = tmp_path / "quota.sqlite"
    ledger = QuotaLedger(db_path=db, limits={"test-model": {"tokens_per_day": 100}})
    ledger.record("test-model", tokens=60, role="runtime")
    assert ledger.used_today("test-model") == 60
    assert ledger.remaining_today("test-model") == 40
    ledger.check_daily_limit("test-model", estimated_tokens=30)

    with pytest.raises(QuotaExhaustedError):
        ledger.check_daily_limit("test-model", estimated_tokens=50)


def test_rate_limiter_acquire():
    rl = RateLimiter(requests_per_min=60, tokens_per_min=10000)
    rl.acquire(estimated_tokens=100)
