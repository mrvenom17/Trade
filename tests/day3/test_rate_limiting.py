"""
═══════════════════════════════════════════════════════════════════════════════
Day 3 Tests: Rate Limiting
═══════════════════════════════════════════════════════════════════════════════
Tests the rate limit defense logic:
  - Local 2-second cooldown between orders
  - Exchange rate limit tracking (X-MBX-USED-1M)
  - 60-second backoff on HTTP 429
"""
import pytest
import time


# ── Rate Limiter (mirrors C++ AsyncRestEngine logic) ─────────────────────────

class RateLimiter:
    """Python reference implementation of C++ rate limit logic."""

    def __init__(self, cooldown_ms: int = 2000, max_rate_1m: int = 1000,
                 backoff_ms: int = 60000):
        self.cooldown_ms = cooldown_ms
        self.max_rate_1m = max_rate_1m
        self.backoff_ms = backoff_ms
        self.last_order_time_ms = 0
        self.backoff_until_ms = 0
        self.rate_used_1m = 0

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    def is_rate_limited(self) -> bool:
        now = self._now_ms()
        if now < self.backoff_until_ms:
            return True
        if now - self.last_order_time_ms < self.cooldown_ms:
            return True
        if self.rate_used_1m > self.max_rate_1m:
            return True
        return False

    def record_order(self):
        self.last_order_time_ms = self._now_ms()

    def on_429(self):
        self.backoff_until_ms = self._now_ms() + self.backoff_ms

    def set_exchange_rate(self, used: int):
        self.rate_used_1m = used


# ═══════════════════════════════════════════════════════════════════════════════
# TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestLocalCooldown:
    def test_not_limited_initially(self):
        rl = RateLimiter()
        assert rl.is_rate_limited() is False

    def test_limited_after_order(self):
        rl = RateLimiter()
        rl.record_order()
        assert rl.is_rate_limited() is True

    def test_unlimited_after_cooldown(self):
        rl = RateLimiter(cooldown_ms=50)
        rl.record_order()
        assert rl.is_rate_limited() is True
        time.sleep(0.06)  # Wait 60ms > 50ms cooldown
        assert rl.is_rate_limited() is False

    def test_cooldown_resets_on_new_order(self):
        rl = RateLimiter(cooldown_ms=50)
        rl.record_order()
        time.sleep(0.03)
        rl.record_order()
        assert rl.is_rate_limited() is True
        time.sleep(0.06)
        assert rl.is_rate_limited() is False

    def test_default_cooldown_is_2_seconds(self):
        rl = RateLimiter()
        assert rl.cooldown_ms == 2000


class TestExchangeRateLimit:
    def test_not_limited_below_threshold(self):
        rl = RateLimiter()
        rl.set_exchange_rate(500)
        assert rl.is_rate_limited() is False

    def test_limited_above_threshold(self):
        rl = RateLimiter()
        rl.set_exchange_rate(1001)
        assert rl.is_rate_limited() is True

    def test_limited_at_threshold(self):
        rl = RateLimiter()
        rl.set_exchange_rate(1000)
        assert rl.is_rate_limited() is False  # > not >=

    def test_recovers_when_rate_drops(self):
        rl = RateLimiter()
        rl.set_exchange_rate(1001)
        assert rl.is_rate_limited() is True
        rl.set_exchange_rate(500)
        assert rl.is_rate_limited() is False

    def test_default_max_rate_is_1000(self):
        rl = RateLimiter()
        assert rl.max_rate_1m == 1000


class TestHTTP429Backoff:
    def test_429_triggers_backoff(self):
        rl = RateLimiter(backoff_ms=100)
        rl.on_429()
        assert rl.is_rate_limited() is True

    def test_429_backoff_expires(self):
        rl = RateLimiter(backoff_ms=50)
        rl.on_429()
        assert rl.is_rate_limited() is True
        time.sleep(0.06)
        assert rl.is_rate_limited() is False

    def test_default_backoff_is_60_seconds(self):
        rl = RateLimiter()
        assert rl.backoff_ms == 60000

    def test_429_overrides_cooldown(self):
        """429 backoff should block even after cooldown expires."""
        rl = RateLimiter(cooldown_ms=50, backoff_ms=200)
        rl.record_order()
        rl.on_429()
        time.sleep(0.06)  # Cooldown expired but backoff still active
        assert rl.is_rate_limited() is True

    def test_multiple_429s_extend_backoff(self):
        rl = RateLimiter(backoff_ms=100)
        rl.on_429()
        time.sleep(0.05)
        rl.on_429()  # Reset backoff at 50ms mark
        time.sleep(0.06)
        # 110ms since second 429 call: 50+60=110ms, backoff is 100ms from *second* call
        # This should still be limited since we called on_429 at ~50ms, so backoff until ~150ms
        # We are at ~110ms from start, ~60ms from second 429
        # Since backoff is 100ms from the second 429, we're still within it
        assert rl.is_rate_limited() is True


class TestCombinedLimiting:
    def test_all_three_limits_independent(self):
        rl = RateLimiter(cooldown_ms=50, backoff_ms=50)

        # Cooldown
        rl.record_order()
        assert rl.is_rate_limited() is True
        time.sleep(0.06)
        assert rl.is_rate_limited() is False

        # Exchange rate
        rl.set_exchange_rate(1001)
        assert rl.is_rate_limited() is True
        rl.set_exchange_rate(0)
        assert rl.is_rate_limited() is False

        # 429 backoff
        rl.on_429()
        assert rl.is_rate_limited() is True
        time.sleep(0.06)
        assert rl.is_rate_limited() is False
