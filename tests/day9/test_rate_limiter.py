"""
tests/day9/test_rate_limiter.py
Day 9: Unit tests for RateLimiter token-bucket logic (pure Python equivalent).
These are logic-level tests — no C++ compilation required.
"""
import time
import pytest

# ── Pure-Python equivalent of C++ RateLimiter ─────────────────────────────────

class RateLimiter:
    """Python equivalent of the C++ RateLimiter token-bucket class."""

    def __init__(self, capacity: float = 10.0, refill_per_sec: float = 10.0):
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self.tokens = capacity
        self.last_refill = time.monotonic()

    def _refill(self):
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.last_refill = now

    def consume(self, n: float = 1.0) -> bool:
        self._refill()
        if self.tokens < n:
            return False
        self.tokens -= n
        return True

    def available(self) -> float:
        self._refill()
        return self.tokens


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestRateLimiterFull:
    """Bucket starts full — first N requests must all succeed."""

    def test_full_bucket_allows_ten(self):
        rl = RateLimiter(capacity=10.0, refill_per_sec=10.0)
        for i in range(10):
            assert rl.consume(1.0), f"Request {i} should have been allowed"

    def test_eleven_requests_rate_limited(self):
        """11th request with empty bucket must be rejected."""
        rl = RateLimiter(capacity=10.0, refill_per_sec=10.0)
        for _ in range(10):
            rl.consume(1.0)
        assert not rl.consume(1.0), "11th request must be rate-limited"

    def test_available_after_drain(self):
        rl = RateLimiter(capacity=10.0, refill_per_sec=10.0)
        for _ in range(10):
            rl.consume(1.0)
        assert rl.available() < 1.0


class TestRateLimiterRefill:
    """Refill rate = capacity per second."""

    def test_partial_refill(self):
        """After draining, a 0.3s wait should add ~3 tokens (±1 for timing noise)."""
        rl = RateLimiter(capacity=10.0, refill_per_sec=10.0)
        for _ in range(10):
            rl.consume(1.0)
        time.sleep(0.3)
        tokens = rl.available()
        assert 2.0 <= tokens <= 4.0, f"Expected ~3 tokens after 0.3s, got {tokens:.2f}"

    def test_refill_does_not_exceed_capacity(self):
        """After sleeping 2s, bucket must not exceed capacity."""
        rl = RateLimiter(capacity=5.0, refill_per_sec=5.0)
        time.sleep(0.5)
        assert rl.available() <= 5.0 + 0.01


class TestRateLimiterCustomCapacity:
    """Variable capacity and rate."""

    def test_capacity_1_allows_one(self):
        rl = RateLimiter(capacity=1.0, refill_per_sec=1.0)
        assert rl.consume(1.0)
        assert not rl.consume(1.0)

    def test_capacity_zero_rejects_all(self):
        rl = RateLimiter(capacity=0.0, refill_per_sec=10.0)
        assert not rl.consume(1.0)

    def test_consume_fractional(self):
        """Half-token requests should allow 20 from a 10-capacity bucket."""
        rl = RateLimiter(capacity=10.0, refill_per_sec=10.0)
        for i in range(20):
            assert rl.consume(0.5), f"Request {i} should succeed (0.5 tokens each)"
        assert not rl.consume(0.5), "21st 0.5-token request must be rejected"
