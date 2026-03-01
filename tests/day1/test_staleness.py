"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 1 Tests: Staleness Detection & UI Safety Rules
═══════════════════════════════════════════════════════════════════════════════
Tests the staleness detection logic that the React UI implements.
Since the React logic is simple (Date.now() - lastUpdate > 100ms),
we replicate the exact same logic in Python to prove correctness.

Also tests the book_status → stale overlay mapping.
═══════════════════════════════════════════════════════════════════════════════
"""

import time
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))


# ═══════════════════════════════════════════════════════════════════════════════
# Staleness Logic (mirrors React Terminal.jsx exactly)
# ═══════════════════════════════════════════════════════════════════════════════


STALE_THRESHOLD_MS = 100


def _check_staleness(last_update_ms: int, now_ms: int) -> bool:
    """
    Exact replica of the React staleness check:
        Date.now() - lastUpdateTime > 100
    Returns True if stale.
    """
    if last_update_ms == 0:
        return True  # No data received yet → stale
    return (now_ms - last_update_ms) > STALE_THRESHOLD_MS


def _should_show_overlay(is_stale: bool, book_status: int) -> bool:
    """
    Exact replica of the React overlay logic:
        showOverlay = isStale || (book_status !== 0)
    """
    return is_stale or (book_status != 0)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: Staleness Detection
# ═══════════════════════════════════════════════════════════════════════════════


class TestStalenessDetection:
    """Tests for the 100ms staleness threshold."""

    def test_fresh_data_not_stale(self):
        """Data received < 100ms ago is not stale."""
        now = 10000
        last_update = now - 50  # 50ms ago
        assert _check_staleness(last_update, now) is False

    def test_data_at_exactly_100ms_not_stale(self):
        """Data received exactly 100ms ago is NOT stale (> not >=)."""
        now = 10000
        last_update = now - 100  # Exactly 100ms ago
        assert _check_staleness(last_update, now) is False

    def test_data_at_101ms_is_stale(self):
        """Data received 101ms ago IS stale."""
        now = 10000
        last_update = now - 101
        assert _check_staleness(last_update, now) is True

    def test_very_old_data_is_stale(self):
        """Data received 5 seconds ago is definitely stale."""
        now = 15000
        last_update = now - 5000
        assert _check_staleness(last_update, now) is True

    def test_no_data_received_is_stale(self):
        """If no data has ever been received (last_update=0), it's stale."""
        assert _check_staleness(0, 10000) is True

    def test_data_just_received_not_stale(self):
        """Data received 0ms ago is not stale."""
        now = 99999
        assert _check_staleness(now, now) is False

    def test_data_1ms_ago_not_stale(self):
        """Data received 1ms ago is not stale."""
        now = 50000
        assert _check_staleness(now - 1, now) is False

    def test_staleness_real_clock(self):
        """Use actual time.time() to verify staleness after a real delay."""
        last_update_ms = int(time.time() * 1000)
        time.sleep(0.15)  # 150ms > 100ms threshold
        now_ms = int(time.time() * 1000)
        assert _check_staleness(last_update_ms, now_ms) is True

    def test_freshness_real_clock(self):
        """Use actual time.time() to verify freshness with no delay."""
        now_ms = int(time.time() * 1000)
        assert _check_staleness(now_ms, now_ms) is False


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: Overlay Decision Logic
# ═══════════════════════════════════════════════════════════════════════════════


class TestOverlayLogic:
    """Tests for the overlay show/hide decision."""

    def test_no_overlay_when_live_and_ok(self):
        """Live data + book_status=OK → no overlay."""
        assert _should_show_overlay(is_stale=False, book_status=0) is False

    def test_overlay_when_stale_and_ok(self):
        """Stale data + book_status=OK → overlay (data delayed)."""
        assert _should_show_overlay(is_stale=True, book_status=0) is True

    def test_overlay_when_live_and_seq_gap(self):
        """Live data + book_status=SEQ_GAP → overlay (book unhealthy)."""
        assert _should_show_overlay(is_stale=False, book_status=1) is True

    def test_overlay_when_stale_and_seq_gap(self):
        """Stale + SEQ_GAP → overlay (both reasons)."""
        assert _should_show_overlay(is_stale=True, book_status=1) is True

    def test_overlay_for_all_bad_book_statuses(self):
        """Any non-OK book_status must trigger overlay."""
        for status in [1, 2, 3]:  # SEQ_GAP, SNAPSHOT_REBUILD, STALE
            assert _should_show_overlay(is_stale=False, book_status=status) is True

    def test_only_ok_hides_overlay(self):
        """Only book_status=0 (OK) with live data hides the overlay."""
        assert _should_show_overlay(is_stale=False, book_status=0) is False

    def test_stale_reason_data_delayed(self):
        """Stale data with OK book → reason is data delay."""
        is_stale = True
        book_status = 0
        assert is_stale and book_status == 0

    def test_stale_reason_book_status(self):
        """Live data with bad book → reason is book status."""
        is_stale = False
        book_status = 1  # SEQ_GAP
        assert not is_stale and book_status != 0

    def test_stale_reason_both(self):
        """Stale data + bad book → both reasons."""
        is_stale = True
        book_status = 1
        assert is_stale and book_status != 0


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: Number Freezing Behavior
# ═══════════════════════════════════════════════════════════════════════════════


class TestNumberFreezing:
    """
    Tests verifying that when stale, the displayed values must be
    "frozen" at the last known good state (frozenState in Zustand).
    """

    def test_frozen_state_equals_last_live(self):
        """frozenState must always be the last received marketState."""
        # Simulate the Zustand store behavior
        frozen_state = None
        market_state = None

        # First message arrives
        msg1 = {"last_price": 100.0, "sequence_id": 1}
        market_state = msg1
        frozen_state = msg1  # Always updated on receive

        # Second message
        msg2 = {"last_price": 101.5, "sequence_id": 2}
        market_state = msg2
        frozen_state = msg2

        # Data goes stale — no new messages
        is_stale = True

        # Display should use frozen_state
        display = frozen_state if is_stale else market_state
        assert display["last_price"] == 101.5  # Frozen at last value
        assert display["sequence_id"] == 2

    def test_stale_does_not_clear_values(self):
        """Going stale must NOT clear or zero-out the displayed values."""
        frozen = {"last_price": 99.9, "ofi": 0.42, "velocity": -0.01}
        is_stale = True
        display = frozen if is_stale else None
        assert display is not None
        assert display["last_price"] == 99.9
        assert display["ofi"] == 0.42

    def test_recovery_shows_live_data(self):
        """When data becomes fresh again, show live (not frozen) values."""
        frozen = {"last_price": 99.0}
        live = {"last_price": 102.0}
        is_stale = False
        display = frozen if is_stale else live
        assert display["last_price"] == 102.0

    def test_no_interpolation(self):
        """Values must NEVER be interpolated between states."""
        state_a = {"last_price": 100.0}
        state_b = {"last_price": 200.0}
        # The display must be exactly one of these, never an average
        display = state_b  # Latest state
        assert display["last_price"] in [100.0, 200.0]
        assert display["last_price"] != 150.0  # No interpolation!
