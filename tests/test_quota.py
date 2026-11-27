"""Tests for QuotaLedger and RateLimiter."""
from pathlib import Path

from forgeai.llm.quota import QuotaLedger, RateLimiter


def test_quota_ledger_records_and_enforces_limit(tmp_path: Path):
    db = tmp_path / "quota.sqlite"
    ledger = QuotaLedger(db_path=db)
    ledger.record("groq", "test-model", prompt_tokens=40, completion_tokens=20)
    usage = ledger.today_usage("groq", "test-model")
    assert usage["total_tokens"] == 60
    assert not ledger.would_exceed("groq", "test-model", estimated_tokens=30, daily_token_limit=100)
    assert ledger.would_exceed("groq", "test-model", estimated_tokens=50, daily_token_limit=100)
    ledger.close()


def test_rate_limiter_throttle():
    rl = RateLimiter(requests_per_min=60, tokens_per_min=10000)
    rl.throttle(estimated_tokens=100)
    rl.record_actual(120)
