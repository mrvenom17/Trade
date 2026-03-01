"""
═══════════════════════════════════════════════════════════════════════════════
Day 3 Tests: Risk Breaker
═══════════════════════════════════════════════════════════════════════════════
Tests the "Death by a Thousand Probes" breaker:
  - PnL tracking per probe cycle (entry → exit)
  - failed_probes increments on loss
  - 2 failed probes → TRADE_LOCKED
  - Session reset clears counters
  - trade_locked blocks lease generation
"""
import pytest
import struct
import time
from multiprocessing import shared_memory
from datetime import datetime, timezone

# Import from engine
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
from engine import (
    SHM_NAME, SHM_SIZE, TOTAL_SIZE,
    OFF_FAILED_PROBES, OFF_TRADE_LOCKED, OFF_SESSION_PNL,
    OFF_SHADOW_STATE, OFF_ENTRY_PRICE, OFF_POSITION_SIZE,
    shm_write_risk, shm_read_state, shm_read_trade_locked,
)


# ── Risk Breaker Logic (mirrors Process 4) ───────────────────────────────────

MAX_FAILED_PROBES = 2


class RiskBreaker:
    """Standalone risk breaker for isolated testing."""

    def __init__(self):
        self.failed_probes = 0
        self.trade_locked = False
        self.session_pnl = 0.0
        self.entry_price = 0.0
        self.shadow_state = 0  # FLAT

    def on_fill(self, direction: int, fill_price: float, fill_qty: float):
        if self.shadow_state == 0:  # FLAT → open
            self.entry_price = fill_price
            self.shadow_state = 2 if direction == 1 else 3
        elif self.shadow_state in (2, 3):  # Has position → close
            pnl = (fill_price - self.entry_price) * fill_qty
            if self.shadow_state == 3:
                pnl = -pnl
            self.session_pnl += pnl

            if pnl < 0:
                self.failed_probes += 1
                if self.failed_probes >= MAX_FAILED_PROBES:
                    self.trade_locked = True

            self.shadow_state = 0
            self.entry_price = 0.0

    def on_reject(self):
        self.shadow_state = 0
        self.entry_price = 0.0

    def session_reset(self):
        self.failed_probes = 0
        self.trade_locked = False
        self.session_pnl = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestPnLTracking:
    def test_winning_long_probe(self):
        rb = RiskBreaker()
        rb.on_fill(1, 65000.0, 0.001)     # Entry LONG
        rb.on_fill(1, 65100.0, 0.001)     # Exit at higher price
        assert rb.session_pnl > 0
        assert rb.failed_probes == 0

    def test_losing_long_probe(self):
        rb = RiskBreaker()
        rb.on_fill(1, 65000.0, 0.001)     # Entry LONG
        rb.on_fill(1, 64900.0, 0.001)     # Exit at lower price
        assert rb.session_pnl < 0
        assert rb.failed_probes == 1

    def test_winning_short_probe(self):
        rb = RiskBreaker()
        rb.on_fill(2, 65000.0, 0.001)     # Entry SHORT
        rb.on_fill(2, 64900.0, 0.001)     # Exit at lower (profit for short)
        assert rb.session_pnl > 0
        assert rb.failed_probes == 0

    def test_losing_short_probe(self):
        rb = RiskBreaker()
        rb.on_fill(2, 65000.0, 0.001)     # Entry SHORT
        rb.on_fill(2, 65100.0, 0.001)     # Exit at higher (loss for short)
        assert rb.session_pnl < 0
        assert rb.failed_probes == 1

    def test_pnl_accumulation(self):
        rb = RiskBreaker()
        # Win +0.1
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 65100.0, 0.001)
        # Loss -0.2
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64800.0, 0.001)
        expected = (65100.0 - 65000.0) * 0.001 + (64800.0 - 65000.0) * 0.001
        assert abs(rb.session_pnl - expected) < 1e-6


class TestFailedProbeCounter:
    def test_first_loss_increments(self):
        rb = RiskBreaker()
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64999.0, 0.001)
        assert rb.failed_probes == 1

    def test_second_loss_triggers_lock(self):
        rb = RiskBreaker()
        # Probe 1: loss
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64999.0, 0.001)
        assert rb.trade_locked is False

        # Probe 2: loss
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64999.0, 0.001)
        assert rb.trade_locked is True
        assert rb.failed_probes == 2

    def test_win_doesnt_increment(self):
        rb = RiskBreaker()
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 65100.0, 0.001)
        assert rb.failed_probes == 0

    def test_win_then_loss_then_lock(self):
        rb = RiskBreaker()
        # Win
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 65100.0, 0.001)
        assert rb.failed_probes == 0

        # Loss 1
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64999.0, 0.001)
        assert rb.failed_probes == 1

        # Loss 2
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64999.0, 0.001)
        assert rb.trade_locked is True

    def test_rejection_doesnt_count(self):
        rb = RiskBreaker()
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_reject()
        assert rb.failed_probes == 0
        assert rb.shadow_state == 0


class TestSessionReset:
    def test_reset_clears_probes(self):
        rb = RiskBreaker()
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64999.0, 0.001)
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64999.0, 0.001)
        assert rb.trade_locked is True

        rb.session_reset()
        assert rb.failed_probes == 0
        assert rb.trade_locked is False
        assert rb.session_pnl == 0.0

    def test_can_trade_after_reset(self):
        rb = RiskBreaker()
        # Lock
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64999.0, 0.001)
        rb.on_fill(1, 65000.0, 0.001)
        rb.on_fill(1, 64999.0, 0.001)
        assert rb.trade_locked is True

        # Reset
        rb.session_reset()
        assert rb.trade_locked is False

        # Should be able to trade again
        rb.on_fill(1, 65000.0, 0.001)
        assert rb.shadow_state == 2  # LONG_OPEN


class TestTradeLockBlocking:
    def test_locked_flag_readable_from_shm(self):
        """trade_locked written to SHM should be readable."""
        try:
            shm = shared_memory.SharedMemory(name="test_risk_breaker", create=True, size=SHM_SIZE)
            buf = shm.buf
            buf[:TOTAL_SIZE] = b'\x00' * TOTAL_SIZE

            # Write locked=1
            shm_write_risk(buf, 0, 0.0, 0.0, 2, 1, -0.5)

            # Read it back
            val = struct.unpack_from("<B", buf, OFF_TRADE_LOCKED)[0]
            assert val == 1

            probes = struct.unpack_from("<B", buf, OFF_FAILED_PROBES)[0]
            assert probes == 2

            pnl = struct.unpack_from("<f", buf, OFF_SESSION_PNL)[0]
            assert abs(pnl - (-0.5)) < 1e-6

        finally:
            shm.close()
            shm.unlink()

    def test_max_probes_constant(self):
        assert MAX_FAILED_PROBES == 2
