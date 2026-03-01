"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 2 Tests: Incremental Volume Profile
═══════════════════════════════════════════════════════════════════════════════
Tests O(1) bin updates, VPOC tracking, no full-array scans.
═══════════════════════════════════════════════════════════════════════════════
"""

import math
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from engine import IncrementalVolumeProfile


class TestBinAssignment:
    """Tests for price → bin key mapping."""

    def test_exact_bin_boundary(self):
        """Price exactly on bin boundary → bins to that level."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(100.0, 1.0)
        assert 100 in vp.bins

    def test_mid_bin(self):
        """Price in middle of bin → floors to bin lower bound."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(105.5, 1.0)
        assert 100 in vp.bins

    def test_just_below_boundary(self):
        """Price just below next boundary → stays in lower bin."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(109.99, 1.0)
        assert 100 in vp.bins
        assert 110 not in vp.bins

    def test_btc_scale_bins(self):
        """BTC prices (~97000) → correct bin assignment."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(97234.56, 1.0)
        assert 97230 in vp.bins

    def test_custom_bin_size(self):
        """Custom bin size (e.g., 50) works correctly."""
        vp = IncrementalVolumeProfile(bin_size=50.0)
        vp.update(97234.56, 1.0)
        assert 97200 in vp.bins


class TestIncrementalUpdate:
    """Tests for O(1) volume accumulation."""

    def test_single_update(self):
        """Single tick → bin gets abs(velocity)."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(100.0, 1.5)
        assert vp.bins[100] == 1.5

    def test_multiple_updates_same_bin(self):
        """Multiple ticks in same bin → volumes accumulate."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(100.0, 1.0)
        vp.update(103.0, 2.0)
        vp.update(107.0, 3.0)
        assert vp.bins[100] == 6.0

    def test_negative_velocity_uses_abs(self):
        """Negative velocity → abs(velocity) is added."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(100.0, -5.0)
        assert vp.bins[100] == 5.0

    def test_zero_velocity(self):
        """Zero velocity → no volume added but bin exists."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(100.0, 0.0)
        assert vp.bins[100] == 0.0

    def test_many_bins(self):
        """Updates across many bins → all tracked independently."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        for price in range(97000, 98000, 10):
            vp.update(float(price), 1.0)
        assert len(vp.bins) == 100


class TestVPOCTracking:
    """Tests for dynamic VPOC (highest volume bin) tracking."""

    def test_initial_vpoc_zero(self):
        """Before any updates, VPOC is 0."""
        vp = IncrementalVolumeProfile()
        assert vp.get_vpoc() == 0.0

    def test_single_bin_is_vpoc(self):
        """With one bin updated, it becomes VPOC."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(100.0, 1.0)
        assert vp.get_vpoc() == 100.0

    def test_vpoc_follows_highest_volume(self):
        """VPOC switches when another bin exceeds current max."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(100.0, 5.0)
        assert vp.get_vpoc() == 100.0

        vp.update(200.0, 10.0)  # New bin with higher volume
        assert vp.get_vpoc() == 200.0

    def test_vpoc_stays_if_not_exceeded(self):
        """VPOC doesn't change if new bin has less volume."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vp.update(100.0, 10.0)
        vp.update(200.0, 3.0)
        assert vp.get_vpoc() == 100.0  # 100 still has more

    def test_vpoc_returns_float(self):
        """VPOC level must be a float for SharedMemory packing."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        vpoc = vp.update(97230.0, 1.0)
        assert isinstance(vpoc, float)

    def test_vpoc_incremental_no_full_scan(self):
        """VPOC update is O(1) — only compares new bin vs current max.
        We verify this by checking internal state, not timing."""
        vp = IncrementalVolumeProfile(bin_size=10.0)
        # Build up 1000 bins
        for i in range(1000):
            vp.update(float(i * 10), 1.0)

        # Now update one bin to become new VPOC
        vp.update(5000.0, 999.0)  # Massively exceeds all others
        assert vp.get_vpoc() == 5000.0
        # Key: vpoc_volume is tracked, not recalculated
        assert vp.vpoc_volume == 1000.0  # 1.0 (initial) + 999.0


class TestVPOCWithRealPrices:
    """Integration test with realistic BTC price sequences."""

    def test_btc_concentration(self):
        """Simulates activity concentrated at a price level."""
        vp = IncrementalVolumeProfile(bin_size=10.0)

        # Most activity at 97230
        for _ in range(50):
            vp.update(97235.0, 2.0)  # Bin: 97230

        # Some activity elsewhere
        for p in range(97200, 97300, 10):
            vp.update(float(p), 0.5)

        assert vp.get_vpoc() == 97230.0
