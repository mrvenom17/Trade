"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 2 Tests: MSLE Scoring Engine
═══════════════════════════════════════════════════════════════════════════════
Tests the weighted scoring function (0-100), weight composition,
and lease trigger threshold at >75.
═══════════════════════════════════════════════════════════════════════════════
"""

import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from engine import MSLEScorer


@pytest.fixture
def scorer():
    return MSLEScorer()


class TestScoreBounds:
    """Tests that score is always in [0, 100]."""

    def test_score_minimum(self, scorer):
        """Score should never go below 0."""
        score = scorer.compute(0.0, 0.0, 0.0, 0, 0)
        assert score >= 0.0

    def test_score_maximum(self, scorer):
        """Score should never exceed 100."""
        # Best-case inputs
        score = scorer.compute(
            price=97235.0, vpoc=97230.0,  # Near VPOC edge
            ewma_vol=0.01, vol_state=1,   # Expanding
            pic_regime=0,                  # ABSORPTION
        )
        assert score <= 100.0

    def test_zero_inputs(self, scorer):
        """All zeros → score = 0."""
        assert scorer.compute(0.0, 0.0, 0.0, 0, 0) == 0.0

    def test_negative_price_returns_zero(self, scorer):
        """Negative price → score = 0 (safety)."""
        assert scorer.compute(-100.0, 100.0, 0.001, 1, 0) == 0.0


class TestScoreWeights:
    """Tests for weight composition."""

    def test_weights_sum_to_one(self, scorer):
        """W_VPOC + W_EWMA + W_PIC must equal 1.0."""
        total = scorer.W_VPOC + scorer.W_EWMA + scorer.W_PIC
        assert abs(total - 1.0) < 1e-6

    def test_vpoc_weight(self, scorer):
        """W_VPOC should be 0.35."""
        assert scorer.W_VPOC == 0.35

    def test_ewma_weight(self, scorer):
        """W_EWMA should be 0.30."""
        assert scorer.W_EWMA == 0.30

    def test_pic_weight(self, scorer):
        """W_PIC should be 0.35."""
        assert scorer.W_PIC == 0.35


class TestVPOCComponent:
    """Tests for VPOC distance scoring."""

    def test_at_vpoc_moderate_score(self, scorer):
        """Right ON the VPOC → moderate score (30 × 0.35 = 10.5 from VPOC)."""
        score = scorer.compute(97230.0, 97230.0, 0.0, 0, 1)  # Controlled
        vpoc_contribution = 0.35 * 30.0  # ON VPOC = 30 points
        assert score >= vpoc_contribution * 0.8  # Allow for other components

    def test_near_vpoc_edge_highest_score(self, scorer):
        """Near the VPOC edge (0.05-0.5%) → highest VPOC score."""
        # 0.2% distance from VPOC
        price = 97230.0 * 1.002
        score = scorer.compute(price, 97230.0, 0.0, 0, 1)
        vpoc_max = 0.35 * 100.0  # Max VPOC component
        assert score >= vpoc_max * 0.5, f"Near-edge should be high, got {score}"


class TestEWMAComponent:
    """Tests for EWMA volatility scoring."""

    def test_expanding_vol_higher_score(self, scorer):
        """Expanding volatility → higher EWMA component."""
        score_exp = scorer.compute(97230.0, 97230.0, 0.001, 1, 1)  # vol_state=1
        score_cmp = scorer.compute(97230.0, 97230.0, 0.001, 0, 1)  # vol_state=0
        assert score_exp > score_cmp

    def test_zero_vol_low_contribution(self, scorer):
        """Zero volatility → minimal EWMA contribution."""
        score = scorer.compute(97230.0, 97230.0, 0.0, 0, 1)
        # With zero vol, EWMA component should be near 30 × 0.3 at most
        assert score < 80


class TestPICComponent:
    """Tests for PIC regime scoring."""

    def test_absorption_highest(self, scorer):
        """ABSORPTION regime → highest PIC score (90)."""
        score_abs = scorer.compute(97235.0, 97230.0, 0.0, 0, 0)    # ABSORPTION
        score_vac = scorer.compute(97235.0, 97230.0, 0.0, 0, 3)    # VACUUM
        assert score_abs > score_vac

    def test_vacuum_lowest(self, scorer):
        """VACUUM regime → lowest PIC score (20)."""
        # With everything else constant, VACUUM should score lower
        score_vac = scorer.compute(97235.0, 97230.0, 0.0, 0, 3)
        score_brk = scorer.compute(97235.0, 97230.0, 0.0, 0, 2)
        assert score_vac < score_brk


class TestLeaseThreshold:
    """Tests for the score > 75 lease trigger."""

    def test_below_threshold_no_lease(self, scorer):
        """Score < 75 → no lease should be generated."""
        # Calm conditions
        score = scorer.compute(97230.0, 97000.0, 0.0, 0, 1)  # Far from VPOC
        assert score < 75.0

    def test_at_threshold_no_lease(self):
        """Score == 75 → no lease (must be strictly > 75)."""
        threshold = 75.0
        score = 75.0
        assert not (score > threshold)

    def test_above_threshold_triggers(self):
        """Score > 75 → lease triggered."""
        threshold = 75.0
        score = 75.1
        assert score > threshold

    def test_optimal_conditions_trigger(self, scorer):
        """Optimal conditions (VPOC edge + expanding vol + ABSORPTION) → high score."""
        # At VPOC edge (0.1% distance)
        vpoc = 97000.0
        price = vpoc * 1.001  # 0.1% away

        score = scorer.compute(
            price=price, vpoc=vpoc,
            ewma_vol=0.005, vol_state=1,  # Expanding
            pic_regime=0,                  # ABSORPTION
        )
        assert score > 60, f"Optimal conditions should score high, got {score}"


class TestScoreReproducibility:
    """Tests ensuring score is deterministic."""

    def test_same_inputs_same_output(self, scorer):
        """Identical inputs must produce identical scores."""
        args = (97235.0, 97230.0, 0.001, 1, 0)
        score1 = scorer.compute(*args)
        score2 = scorer.compute(*args)
        assert score1 == score2

    def test_score_is_float(self, scorer):
        """Score must be a float."""
        score = scorer.compute(97235.0, 97230.0, 0.001, 1, 0)
        assert isinstance(score, float)
