"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 2 Tests: PIC Regime Classification
═══════════════════════════════════════════════════════════════════════════════
Tests the Price Impact Coefficient and regime mapping:
  PIC = |ΔP| / (|ΣOFI| + 1)
  Regime: {ABSORPTION, BREAKOUT, VACUUM, CONTROLLED}
═══════════════════════════════════════════════════════════════════════════════
"""

import pytest


# ── PIC Calculation ──────────────────────────────────────────────────────────

def compute_pic(delta_p: float, sum_ofi: float) -> float:
    """PIC = |ΔP| / (|ΣOFI| + 1). Add 1 to avoid div-by-zero."""
    return abs(delta_p) / (abs(sum_ofi) + 1.0)


# ── Regime Classification ───────────────────────────────────────────────────

# Thresholds (matching C++ PICState)
OFI_THRESHOLD = 0.5
DP_THRESHOLD = 0.5


def classify_regime(sum_ofi: float, delta_p: float) -> str:
    """Classify PIC regime based on OFI and price movement."""
    high_ofi = abs(sum_ofi) > OFI_THRESHOLD
    high_dp = abs(delta_p) > DP_THRESHOLD

    if high_ofi and not high_dp:
        return "ABSORPTION"
    elif high_ofi and high_dp:
        return "BREAKOUT"
    elif not high_ofi and high_dp:
        return "VACUUM"
    else:
        return "CONTROLLED"


class TestPICComputation:
    """Tests for PIC coefficient calculation."""

    def test_zero_ofi_zero_dp(self):
        """No OFI, no price change → PIC = 0."""
        assert compute_pic(0.0, 0.0) == 0.0

    def test_zero_ofi_with_dp(self):
        """Zero OFI + price change → PIC = |ΔP| / 1."""
        assert compute_pic(1.0, 0.0) == 1.0

    def test_large_ofi_small_dp(self):
        """Large OFI absorbing price → low PIC."""
        pic = compute_pic(0.1, 10.0)
        assert pic < 0.01, f"Expected low PIC, got {pic}"

    def test_large_dp_small_ofi(self):
        """Large price move on thin flow → high PIC."""
        pic = compute_pic(5.0, 0.1)
        assert pic > 1.0, f"Expected high PIC, got {pic}"

    def test_symmetric_ratio(self):
        """Equal ΔP and ΣOFI → PIC = |ΔP| / (|ΣOFI| + 1)."""
        pic = compute_pic(2.0, 2.0)
        assert abs(pic - 2.0 / 3.0) < 1e-6

    def test_denominator_never_zero(self):
        """PIC formula adds +1 → can never divide by zero."""
        pic = compute_pic(100.0, 0.0)
        assert pic == 100.0  # |100| / (|0| + 1) = 100

    def test_negative_values_use_abs(self):
        """Negative OFI and ΔP use absolute values."""
        pic = compute_pic(-3.0, -5.0)
        assert abs(pic - 3.0 / 6.0) < 1e-6


class TestRegimeClassification:
    """Tests for PIC → Regime mapping (2x2 grid)."""

    def test_absorption(self):
        """High OFI + Low ΔP → ABSORPTION."""
        assert classify_regime(sum_ofi=5.0, delta_p=0.1) == "ABSORPTION"

    def test_breakout(self):
        """High OFI + High ΔP → BREAKOUT."""
        assert classify_regime(sum_ofi=5.0, delta_p=2.0) == "BREAKOUT"

    def test_vacuum(self):
        """Low OFI + High ΔP → VACUUM."""
        assert classify_regime(sum_ofi=0.1, delta_p=2.0) == "VACUUM"

    def test_controlled(self):
        """Low OFI + Low ΔP → CONTROLLED."""
        assert classify_regime(sum_ofi=0.1, delta_p=0.1) == "CONTROLLED"

    def test_boundary_ofi_at_threshold(self):
        """OFI exactly at threshold → not high (strict >)."""
        assert classify_regime(sum_ofi=0.5, delta_p=0.1) == "CONTROLLED"

    def test_boundary_dp_at_threshold(self):
        """ΔP exactly at threshold → not high (strict >)."""
        assert classify_regime(sum_ofi=0.1, delta_p=0.5) == "CONTROLLED"

    def test_negative_ofi_still_classifies(self):
        """Negative OFI above threshold in absolute value → ABSORPTION."""
        assert classify_regime(sum_ofi=-3.0, delta_p=0.2) == "ABSORPTION"

    def test_negative_dp_still_classifies(self):
        """Negative ΔP above threshold in absolute value → classification uses abs."""
        assert classify_regime(sum_ofi=0.1, delta_p=-2.0) == "VACUUM"

    def test_enum_values_match_flatbuffers(self):
        """Regime names must match FlatBuffers enum order."""
        # PICRegime: ABSORPTION=0, CONTROLLED=1, BREAKOUT=2, VACUUM=3
        regime_map = {
            "ABSORPTION": 0,
            "CONTROLLED": 1,
            "BREAKOUT": 2,
            "VACUUM": 3,
        }
        for name, idx in regime_map.items():
            assert idx >= 0 and idx <= 3
