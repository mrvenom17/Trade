"""
Day 5 — NumPy Circular Buffer + Numba JIT for KaufmanER
Validates that the Day 5 numpy+numba implementation produces identical
results to the Day 4 pure-Python deque implementation.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

import numpy as np
import pytest


def reference_kaufman_er(prices, period=14):
    """Pure Python reference implementation (Day 4 deque logic)."""
    if len(prices) < period + 1:
        return 0.0
    direction = abs(prices[-1] - prices[0])
    noise = 0.0
    for i in range(1, len(prices)):
        noise += abs(prices[i] - prices[i - 1])
    if noise < 1e-12:
        return 0.0
    return direction / noise


class TestNumbaKaufmanER:
    """Verify numba JIT ER matches pure-Python reference."""

    def test_trend_up_matches_reference(self):
        """Monotonically increasing prices → ER ≈ 1.0."""
        from engine import KaufmanER
        ker = KaufmanER(period=5)
        prices = [100.0 + i * 2.0 for i in range(6)]
        er = 0.0
        for p in prices:
            er = ker.update(p)
        ref = reference_kaufman_er(prices, period=5)
        assert abs(er - ref) < 1e-6
        assert er > 0.95

    def test_chop_matches_reference(self):
        """Alternating prices → ER ≈ 0.0."""
        from engine import KaufmanER
        ker = KaufmanER(period=5)
        prices = [100.0, 102.0, 100.0, 102.0, 100.0, 102.0]
        er = 0.0
        for p in prices:
            er = ker.update(p)
        ref = reference_kaufman_er(prices, period=5)
        assert abs(er - ref) < 1e-6

    def test_flat_market_returns_zero(self):
        """Flat prices → ER = 0.0 (division-by-zero guard)."""
        from engine import KaufmanER
        ker = KaufmanER(period=3)
        for _ in range(4):
            er = ker.update(50000.0)
        assert er == 0.0

    def test_insufficient_data_returns_zero(self):
        """Less than period+1 prices → ER = 0.0."""
        from engine import KaufmanER
        ker = KaufmanER(period=14)
        for i in range(10):
            er = ker.update(100.0 + i)
        assert er == 0.0

    def test_get_er_without_update(self):
        """get_er() should return last computed ER."""
        from engine import KaufmanER
        ker = KaufmanER(period=3)
        prices = [100.0, 105.0, 110.0, 115.0]
        for p in prices:
            er = ker.update(p)
        assert ker.get_er() == er

    def test_get_er_empty(self):
        """get_er() with no data → 0.0."""
        from engine import KaufmanER
        ker = KaufmanER(period=14)
        assert ker.get_er() == 0.0

    def test_long_sequence_correctness(self):
        """Run 200 prices and verify final ER matches rolling reference."""
        from engine import KaufmanER
        rng = np.random.default_rng(42)
        ker = KaufmanER(period=14)
        prices_list = []
        er = 0.0
        for _ in range(200):
            p = 50000.0 + rng.normal(0, 10)
            prices_list.append(p)
            er = ker.update(p)
        # Compare with rolling reference over last 15 values
        ref = reference_kaufman_er(prices_list[-15:], period=14)
        assert abs(er - ref) < 1e-6

    def test_numba_cache_warm(self):
        """Ensure numba JIT doesn't crash on second invocation (cache hit)."""
        from engine import KaufmanER
        ker1 = KaufmanER(period=5)
        ker2 = KaufmanER(period=5)
        for i in range(6):
            ker1.update(100.0 + i)
            ker2.update(200.0 + i * 3)
        # Both should produce valid ER
        assert ker1.get_er() > 0.0
        assert ker2.get_er() > 0.0

    def test_ring_buffer_wrap(self):
        """After > period+1 updates, ring buffer should still produce correct ER."""
        from engine import KaufmanER
        ker = KaufmanER(period=3)
        # Feed 20 values (far beyond period+1=4)
        prices = [100.0 + i * 0.5 for i in range(20)]
        for p in prices:
            er = ker.update(p)
        ref = reference_kaufman_er(prices[-4:], period=3)
        assert abs(er - ref) < 1e-6

    def test_single_spike(self):
        """Sudden spike after flat → ER should be high."""
        from engine import KaufmanER
        ker = KaufmanER(period=5)
        for _ in range(5):
            ker.update(100.0)
        er = ker.update(200.0)  # Massive spike
        assert er > 0.9  # Direction dominates noise
