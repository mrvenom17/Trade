"""
═══════════════════════════════════════════════════════════════════════════════
Day 4 Tests: Regime Matrix State Machine
═══════════════════════════════════════════════════════════════════════════════
"""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
from engine import (
    RegimeMatrix, VolumeVelocityTracker,
    REGIME_TREND, REGIME_RANGE, REGIME_TRANSITION, REGIME_DEAD,
)


class TestRegimeMatrixTrend:
    def test_high_er_expanding_vol(self):
        rm = RegimeMatrix()
        regime = rm.classify(er=0.8, vol_state=1, price=65000.0,
                            vpoc=65000.0, vol_contracting_rapidly=False,
                            volume_dead=False)
        assert regime == REGIME_TREND

    def test_er_at_threshold(self):
        """ER exactly at 0.6 is NOT > 0.6, so not TREND."""
        rm = RegimeMatrix()
        regime = rm.classify(er=0.6, vol_state=1, price=65000.0,
                            vpoc=65000.0, vol_contracting_rapidly=False,
                            volume_dead=False)
        assert regime != REGIME_TREND  # Should be TRANSITION

    def test_high_er_but_compressing_vol(self):
        """ER > 0.6 but vol not expanding → TRANSITION."""
        rm = RegimeMatrix()
        regime = rm.classify(er=0.8, vol_state=0, price=65000.0,
                            vpoc=65000.0, vol_contracting_rapidly=False,
                            volume_dead=False)
        assert regime == REGIME_TRANSITION


class TestRegimeMatrixRange:
    def test_low_er_compressing_near_vpoc(self):
        rm = RegimeMatrix()
        regime = rm.classify(er=0.2, vol_state=0, price=65000.0,
                            vpoc=65000.0, vol_contracting_rapidly=False,
                            volume_dead=False)
        assert regime == REGIME_RANGE

    def test_low_er_but_far_from_vpoc(self):
        """ER < 0.3 but too far from VPOC → TRANSITION."""
        rm = RegimeMatrix()
        regime = rm.classify(er=0.2, vol_state=0, price=65000.0,
                            vpoc=60000.0, vol_contracting_rapidly=False,
                            volume_dead=False)
        assert regime == REGIME_TRANSITION

    def test_low_er_but_expanding_vol(self):
        """ER < 0.3 but vol expanding → TRANSITION."""
        rm = RegimeMatrix()
        regime = rm.classify(er=0.2, vol_state=1, price=65000.0,
                            vpoc=65000.0, vol_contracting_rapidly=False,
                            volume_dead=False)
        assert regime == REGIME_TRANSITION

    def test_vpoc_proximity_within_half_percent(self):
        rm = RegimeMatrix()
        # 0.48% from VPOC → within 0.5% threshold
        price = 65000.0
        vpoc = 65000.0 * (1 - 0.0048)
        regime = rm.classify(er=0.1, vol_state=0, price=price,
                            vpoc=vpoc, vol_contracting_rapidly=False,
                            volume_dead=False)
        assert regime == REGIME_RANGE


class TestRegimeMatrixTransition:
    def test_middle_er(self):
        rm = RegimeMatrix()
        regime = rm.classify(er=0.45, vol_state=0, price=65000.0,
                            vpoc=65000.0, vol_contracting_rapidly=False,
                            volume_dead=False)
        assert regime == REGIME_TRANSITION

    def test_rapid_vol_contraction_after_trend(self):
        """Was trending, then rapid vol contraction → TRANSITION."""
        rm = RegimeMatrix()
        # First classify as TREND
        rm.classify(er=0.8, vol_state=1, price=65000.0,
                   vpoc=65000.0, vol_contracting_rapidly=False,
                   volume_dead=False)
        # Then rapid contraction
        regime = rm.classify(er=0.45, vol_state=0, price=65000.0,
                            vpoc=65000.0, vol_contracting_rapidly=True,
                            volume_dead=False)
        assert regime == REGIME_TRANSITION


class TestRegimeMatrixDead:
    def test_volume_dead_overrides_everything(self):
        rm = RegimeMatrix()
        # Even with perfect trend conditions
        regime = rm.classify(er=0.9, vol_state=1, price=65000.0,
                            vpoc=65000.0, vol_contracting_rapidly=False,
                            volume_dead=True)
        assert regime == REGIME_DEAD

    def test_volume_dead_overrides_range(self):
        rm = RegimeMatrix()
        regime = rm.classify(er=0.1, vol_state=0, price=65000.0,
                            vpoc=65000.0, vol_contracting_rapidly=False,
                            volume_dead=True)
        assert regime == REGIME_DEAD


class TestRegimeMatrixStateTracking:
    def test_was_trending_tracked(self):
        rm = RegimeMatrix()
        rm.classify(er=0.8, vol_state=1, price=65000.0,
                   vpoc=65000.0, vol_contracting_rapidly=False,
                   volume_dead=False)
        assert rm.was_trending is True

    def test_dead_resets_trending(self):
        rm = RegimeMatrix()
        rm.classify(er=0.8, vol_state=1, price=65000.0,
                   vpoc=65000.0, vol_contracting_rapidly=False,
                   volume_dead=False)
        rm.classify(er=0.8, vol_state=1, price=65000.0,
                   vpoc=65000.0, vol_contracting_rapidly=False,
                   volume_dead=True)
        assert rm.was_trending is False


class TestRegimeEnumValues:
    def test_trend_is_zero(self):
        assert REGIME_TREND == 0

    def test_range_is_one(self):
        assert REGIME_RANGE == 1

    def test_transition_is_two(self):
        assert REGIME_TRANSITION == 2

    def test_dead_is_three(self):
        assert REGIME_DEAD == 3


class TestVolumeVelocityTracker:
    def test_not_dead_initially(self):
        vv = VolumeVelocityTracker()
        assert vv.is_dead(0.1) is False

    def test_not_dead_without_enough_data(self):
        vv = VolumeVelocityTracker()
        for i in range(50):
            vv.update(1.0)
        assert vv.is_dead(0.5) is False  # Less than 100 samples

    def test_dead_below_p5(self):
        vv = VolumeVelocityTracker(window_size=1000)
        # Fill with normal velocities
        for _ in range(500):
            vv.update(1.0)
        for _ in range(500):
            vv.update(2.0)
        # 5th percentile of [1.0 * 500, 2.0 * 500] = 1.0
        assert vv.is_dead(0.001) is True

    def test_not_dead_above_p5(self):
        vv = VolumeVelocityTracker(window_size=1000)
        for _ in range(1000):
            vv.update(1.0)
        assert vv.is_dead(1.5) is False
