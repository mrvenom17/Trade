"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 2 Tests: EWMA Realized Volatility
═══════════════════════════════════════════════════════════════════════════════
Tests λ=0.94 decay, convergence, expansion/compression detection.
  σ²_t = λ · σ²_{t-1} + (1 − λ) · r²_t
═══════════════════════════════════════════════════════════════════════════════
"""

import math
import time
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from engine import EWMAVolatility


class TestEWMAInitialization:
    """Tests for EWMA initial state."""

    def test_initial_variance_zero(self):
        """Before any updates, variance is 0."""
        ewma = EWMAVolatility()
        assert ewma.variance == 0.0

    def test_first_update_returns_zero(self):
        """First price has no return to compute → 0 vol."""
        ewma = EWMAVolatility()
        vol, state = ewma.update(97000.0, time.monotonic_ns())
        assert vol == 0.0
        assert state == 0  # Compressing (no data)

    def test_initialized_after_first_call(self):
        """After first call, EWMA should be initialized."""
        ewma = EWMAVolatility()
        ewma.update(97000.0, time.monotonic_ns())
        assert ewma.initialized is True


class TestEWMAComputation:
    """Tests for EWMA variance update formula."""

    def test_lambda_value(self):
        """λ must be exactly 0.94."""
        assert EWMAVolatility.LAMBDA == 0.94

    def test_variance_increases_on_price_move(self):
        """A price move should increase variance from zero base."""
        ewma = EWMAVolatility()
        t1 = 1_000_000_000  # 1s
        t2 = t1 + 200_000_000  # 200ms later (above 100ms threshold)

        ewma.update(97000.0, t1)
        vol, _ = ewma.update(97100.0, t2)  # $100 move

        assert ewma.variance > 0, "Variance should be positive after a price move"

    def test_formula_correctness(self):
        """Manual verification of σ²_t = 0.94·σ²_{t-1} + 0.06·r²_t."""
        ewma = EWMAVolatility()
        t1 = 1_000_000_000
        t2 = t1 + 200_000_000

        p1, p2 = 100.0, 101.0
        ewma.update(p1, t1)
        ewma.update(p2, t2)

        r = math.log(p2 / p1)
        r_sq = r * r
        expected_var = 0.94 * 0.0 + 0.06 * r_sq  # First update: prev_var = 0

        assert abs(ewma.variance - expected_var) < 1e-12

    def test_decay_toward_zero_without_moves(self):
        """Constant price → variance decays toward zero."""
        ewma = EWMAVolatility()
        t = 1_000_000_000
        ewma.update(97000.0, t)

        # Keep feeding the same price, spaced > 100ms apart
        for i in range(1, 20):
            ewma.update(97000.0, t + i * 200_000_000)

        # After many constant-price ticks, variance should be very small
        assert ewma.variance < 1e-20, f"Variance should decay near zero, got {ewma.variance}"

    def test_ewma_lambda_decay(self):
        """After a single shock, variance decays by λ each period."""
        ewma = EWMAVolatility()
        t = 1_000_000_000

        ewma.update(100.0, t)
        ewma.update(110.0, t + 200_000_000)  # Big shock

        shock_var = ewma.variance

        # Subsequent constant prices should decay variance
        for i in range(2, 10):
            ewma.update(110.0, t + i * 200_000_000)

        assert ewma.variance < shock_var, "Variance should decay after shock stabilizes"


class TestVolState:
    """Tests for expansion/compression state detection."""

    def test_expanding_on_increasing_variance(self):
        """When variance increases, vol_state should be 1 (expanding)."""
        ewma = EWMAVolatility()
        t = 1_000_000_000

        ewma.update(100.0, t)
        _, state = ewma.update(110.0, t + 200_000_000)  # Big move

        assert state == 1  # Expanding

    def test_compressing_on_stable(self):
        """After a shock stabilizes, vol_state should be 0 (compressing)."""
        ewma = EWMAVolatility()
        t = 1_000_000_000

        ewma.update(100.0, t)
        ewma.update(110.0, t + 200_000_000)  # Shock

        # Let it stabilize
        for i in range(3, 20):
            _, state = ewma.update(110.0, t + i * 200_000_000)

        assert state == 0  # Compressing after stabilization

    def test_returns_tuple(self):
        """update() must return (vol, vol_state) tuple."""
        ewma = EWMAVolatility()
        result = ewma.update(100.0, time.monotonic_ns())
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_vol_is_sqrt_variance(self):
        """Returned vol must be sqrt(variance)."""
        ewma = EWMAVolatility()
        t = 1_000_000_000
        ewma.update(100.0, t)
        vol, _ = ewma.update(110.0, t + 200_000_000)

        assert abs(vol - math.sqrt(ewma.variance)) < 1e-10


class TestEWMAEdgeCases:
    """Edge case tests."""

    def test_zero_price_handled(self):
        """Zero price should not crash."""
        ewma = EWMAVolatility()
        t = 1_000_000_000
        ewma.update(100.0, t)
        vol, state = ewma.update(0.0, t + 200_000_000)
        # Should return without error
        assert isinstance(vol, float)

    def test_very_small_move(self):
        """Very small price move should produce very small variance."""
        ewma = EWMAVolatility()
        t = 1_000_000_000
        ewma.update(97000.0000, t)
        ewma.update(97000.0001, t + 200_000_000)

        assert ewma.variance < 1e-15
