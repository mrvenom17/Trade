"""
Day 5 — Anti-Spoofing Tests
Validates that ABSORPTION regime requires aggTrade confirmation.
High OFI without matched trade volume → reclassified as CONTROLLED (spoofed).
"""
import pytest


class PICStateSimulator:
    """Python mirror of the C++ PICState with anti-spoofing logic (Day 5)."""

    OFI_THRESHOLD = 0.5
    DP_THRESHOLD = 0.5

    def classify(self, sum_ofi, dp, agg_net_delta=0.0):
        """Classify regime given OFI sum, price delta, and aggTrade delta."""
        high_ofi = abs(sum_ofi) > self.OFI_THRESHOLD
        high_dp = dp > self.DP_THRESHOLD

        if high_ofi and not high_dp:
            # Day 5: Anti-spoofing check
            if abs(agg_net_delta) > abs(sum_ofi) * 0.3:
                return "ABSORPTION"
            else:
                return "CONTROLLED"  # Spoofed
        elif high_ofi and high_dp:
            return "BREAKOUT"
        elif not high_ofi and high_dp:
            return "VACUUM"
        else:
            return "CONTROLLED"


class TestAntiSpoofing:
    """Test anti-spoofing regime classification."""

    def setup_method(self):
        self.pic = PICStateSimulator()

    def test_real_absorption(self):
        """High OFI + high aggTrade volume → ABSORPTION (real)."""
        regime = self.pic.classify(sum_ofi=2.0, dp=0.1, agg_net_delta=1.5)
        assert regime == "ABSORPTION"

    def test_spoofed_absorption(self):
        """High OFI + NO aggTrade volume → CONTROLLED (spoofed)."""
        regime = self.pic.classify(sum_ofi=2.0, dp=0.1, agg_net_delta=0.01)
        assert regime == "CONTROLLED"

    def test_agg_delta_threshold_boundary(self):
        """aggTrade delta exactly at 30% of OFI → should be CONTROLLED."""
        ofi = 2.0
        threshold = abs(ofi) * 0.3  # = 0.6
        # Below threshold
        regime = self.pic.classify(sum_ofi=ofi, dp=0.1, agg_net_delta=0.59)
        assert regime == "CONTROLLED"

    def test_agg_delta_just_above_threshold(self):
        """aggTrade delta just above 30% of OFI → ABSORPTION."""
        ofi = 2.0
        regime = self.pic.classify(sum_ofi=ofi, dp=0.1, agg_net_delta=0.61)
        assert regime == "ABSORPTION"

    def test_breakout_unaffected(self):
        """BREAKOUT does not require anti-spoofing check."""
        regime = self.pic.classify(sum_ofi=2.0, dp=1.0, agg_net_delta=0.0)
        assert regime == "BREAKOUT"

    def test_vacuum_unaffected(self):
        """VACUUM does not require anti-spoofing check."""
        regime = self.pic.classify(sum_ofi=0.1, dp=1.0, agg_net_delta=0.0)
        assert regime == "VACUUM"

    def test_controlled_unaffected(self):
        """Low OFI + low DP → CONTROLLED regardless of aggTrade."""
        regime = self.pic.classify(sum_ofi=0.1, dp=0.1, agg_net_delta=100.0)
        assert regime == "CONTROLLED"

    def test_negative_ofi_absorption(self):
        """Negative OFI with matching sell aggTrade → ABSORPTION."""
        regime = self.pic.classify(sum_ofi=-2.0, dp=0.1, agg_net_delta=-1.5)
        assert regime == "ABSORPTION"

    def test_negative_ofi_spoofed(self):
        """Negative OFI without matching aggTrade → CONTROLLED."""
        regime = self.pic.classify(sum_ofi=-2.0, dp=0.1, agg_net_delta=0.0)
        assert regime == "CONTROLLED"

    def test_zero_everything(self):
        """All zeros → CONTROLLED."""
        regime = self.pic.classify(sum_ofi=0.0, dp=0.0, agg_net_delta=0.0)
        assert regime == "CONTROLLED"

    def test_opposing_agg_delta_still_absorption(self):
        """aggTrade delta opposing OFI direction but above threshold → ABSORPTION.
        The abs() check means direction doesn't matter, only magnitude."""
        regime = self.pic.classify(sum_ofi=2.0, dp=0.1, agg_net_delta=-1.5)
        assert regime == "ABSORPTION"

    def test_very_small_ofi_small_delta(self):
        """OFI just above threshold + proportional aggTrade → ABSORPTION."""
        regime = self.pic.classify(sum_ofi=0.51, dp=0.1, agg_net_delta=0.2)
        assert regime == "ABSORPTION"

    def test_massive_ofi_no_trades(self):
        """Extreme OFI (spoofing 100 BTC) + zero trades → CONTROLLED."""
        regime = self.pic.classify(sum_ofi=100.0, dp=0.1, agg_net_delta=0.0)
        assert regime == "CONTROLLED"
