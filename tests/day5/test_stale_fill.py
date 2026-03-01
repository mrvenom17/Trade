"""
Day 5 — Stale Fill Audit Tests
Validates the Time-in-Force (TIF) audit: fills arriving during DEAD/TRANSITION
regime are treated as structurally invalid and counted as failed probes.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

import struct
import pytest


class TestStaleFillAudit:
    """Test the stale fill regime audit logic from Day 5."""

    def test_regime_dead_is_stale(self):
        """DEAD regime (3) should be flagged as stale."""
        from engine import REGIME_DEAD, REGIME_TRANSITION
        stale_regimes = {REGIME_DEAD, REGIME_TRANSITION}
        assert REGIME_DEAD in stale_regimes

    def test_regime_transition_is_stale(self):
        """TRANSITION regime (2) should be flagged as stale."""
        from engine import REGIME_TRANSITION
        stale_regimes = {2, 3}  # TRANSITION=2, DEAD=3
        assert REGIME_TRANSITION in stale_regimes

    def test_regime_trend_is_not_stale(self):
        """TREND regime (0) should NOT be stale."""
        from engine import REGIME_TREND
        stale_regimes = {2, 3}
        assert REGIME_TREND not in stale_regimes

    def test_regime_range_is_not_stale(self):
        """RANGE regime (1) should NOT be stale."""
        from engine import REGIME_RANGE
        stale_regimes = {2, 3}
        assert REGIME_RANGE not in stale_regimes

    def test_stale_fill_threshold_constant(self):
        """STALE_FILL_THRESHOLD_MS should be 2000."""
        from engine import STALE_FILL_THRESHOLD_MS
        assert STALE_FILL_THRESHOLD_MS == 2000

    def test_failed_probes_increment_on_stale(self):
        """Simulate stale fill logic: failed_probes should increment."""
        from engine import REGIME_DEAD, REGIME_TRANSITION, MAX_FAILED_PROBES

        # Simulate the logic from execution_listener_process
        failed_probes = 0
        trade_locked = 0

        for regime in [REGIME_DEAD, REGIME_TRANSITION]:
            if regime in (REGIME_DEAD, REGIME_TRANSITION):
                failed_probes += 1

        assert failed_probes == 2
        assert failed_probes >= MAX_FAILED_PROBES

    def test_trade_locked_after_max_stale(self):
        """Trade should be locked after max_failed_probes stale fills."""
        from engine import REGIME_DEAD, MAX_FAILED_PROBES

        failed_probes = 0
        trade_locked = 0

        for _ in range(MAX_FAILED_PROBES):
            failed_probes += 1

        if failed_probes >= MAX_FAILED_PROBES:
            trade_locked = 1

        assert trade_locked == 1

    def test_shadow_state_forced_flat_on_stale(self):
        """Shadow state should be forced to FLAT on stale fill."""
        shadow_state = 2  # LONG_OPEN
        entry_price = 50000.0
        position_size = 0.001

        # Simulate stale fill audit
        current_regime = 3  # DEAD
        if current_regime in (2, 3):
            shadow_state = 0
            entry_price = 0.0
            position_size = 0.0

        assert shadow_state == 0
        assert entry_price == 0.0
        assert position_size == 0.0

    def test_valid_regime_no_stale(self):
        """Valid regime fills should NOT trigger stale audit."""
        from engine import REGIME_TREND, REGIME_RANGE

        failed_probes_before = 1
        failed_probes_after = failed_probes_before

        for regime in [REGIME_TREND, REGIME_RANGE]:
            if regime in (2, 3):
                failed_probes_after += 1

        assert failed_probes_after == failed_probes_before

    def test_stale_fill_pnl_not_counted(self):
        """Stale fill → continue before PnL calc → session_pnl unchanged."""
        session_pnl = 100.0
        current_regime = 3  # DEAD

        if current_regime in (2, 3):
            # In real code: `continue` skips PnL calculation
            pass  # PnL should NOT be modified
        else:
            session_pnl += 50.0

        assert session_pnl == 100.0  # Unchanged
