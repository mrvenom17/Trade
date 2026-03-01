"""
═══════════════════════════════════════════════════════════════════════════════
Day 4 Tests: Kaufman Efficiency Ratio
═══════════════════════════════════════════════════════════════════════════════
"""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
from engine import KaufmanER


class TestKaufmanERInit:
    def test_default_period(self):
        er = KaufmanER()
        assert er.period == 14

    def test_custom_period(self):
        er = KaufmanER(period=20)
        assert er.period == 20

    def test_returns_zero_before_filled(self):
        er = KaufmanER(period=5)
        for i in range(5):
            val = er.update(100.0 + i)
        assert val == 0.0  # Only 5 samples, need 6 (period+1)


class TestKaufmanERFormula:
    def test_perfect_trend_up(self):
        """Monotonically increasing prices → ER ≈ 1.0."""
        er = KaufmanER(period=5)
        for i in range(6):
            result = er.update(100.0 + i * 10.0)
        assert abs(result - 1.0) < 0.01

    def test_perfect_trend_down(self):
        """Monotonically decreasing prices → ER ≈ 1.0."""
        er = KaufmanER(period=5)
        for i in range(6):
            result = er.update(100.0 - i * 10.0)
        assert abs(result - 1.0) < 0.01

    def test_zigzag_chop(self):
        """Alternating up/down prices → ER ≈ 0.0."""
        er = KaufmanER(period=10)
        prices = [100, 110, 100, 110, 100, 110, 100, 110, 100, 110, 100]
        for p in prices:
            result = er.update(float(p))
        # Start and end are the same → direction = 0
        assert result < 0.1

    def test_partial_trend(self):
        """Mix of trend and noise → ER between 0 and 1."""
        er = KaufmanER(period=5)
        prices = [100, 102, 101, 104, 103, 106]
        for p in prices:
            result = er.update(float(p))
        assert 0.3 < result < 1.0

    def test_rolling_window(self):
        """New prices push out old ones due to deque maxlen."""
        er = KaufmanER(period=3)
        # Fill with trend then flat
        prices = [100, 110, 120, 130, 130, 130, 130]
        for p in prices:
            result = er.update(float(p))
        # Last 4 prices: 130, 130, 130, 130 → direction=0
        assert result < 0.01


class TestKaufmanEREdgeCases:
    def test_flat_prices_zero_denominator(self):
        """All same prices → noise=0 → ER=0 (not crash)."""
        er = KaufmanER(period=5)
        for _ in range(10):
            result = er.update(65000.0)
        assert result == 0.0

    def test_single_price_change(self):
        """Only last price differs → ER still valid."""
        er = KaufmanER(period=5)
        for _ in range(5):
            er.update(100.0)
        result = er.update(110.0)
        # direction = 10, noise = 10 → ER = 1.0
        assert abs(result - 1.0) < 0.01

    def test_negative_prices(self):
        """Should work with negative values (e.g., derivatives)."""
        er = KaufmanER(period=3)
        prices = [-10, -8, -6, -4]
        for p in prices:
            result = er.update(float(p))
        assert abs(result - 1.0) < 0.01

    def test_very_small_price_changes(self):
        """Near-zero changes should not cause floating point issues."""
        er = KaufmanER(period=5)
        for i in range(6):
            result = er.update(1.0 + i * 1e-10)
        # Perfect trend, just very small
        assert result > 0.9 or result == 0.0  # Zero if below epsilon guard

    def test_get_er_without_update(self):
        er = KaufmanER(period=3)
        assert er.get_er() == 0.0

    def test_get_er_matches_update(self):
        er = KaufmanER(period=3)
        prices = [100, 110, 120, 130]
        for p in prices:
            er.update(float(p))
        assert abs(er.get_er() - 1.0) < 0.01
