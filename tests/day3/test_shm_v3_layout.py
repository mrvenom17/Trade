"""
═══════════════════════════════════════════════════════════════════════════════
Day 3 Tests: SharedMemory v3 Layout
═══════════════════════════════════════════════════════════════════════════════
Verifies Day 3 field offsets, backward compatibility with Day 1/2,
no overlaps, and round-trip read/write for all new fields.
"""
import pytest
import struct
from multiprocessing import shared_memory

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
from engine import (
    SHM_SIZE, TOTAL_SIZE,
    # Day 1 offsets
    OFF_TIMESTAMP_WALL, OFF_SEQUENCE_ID, OFF_UPDATE_MASK, OFF_BOOK_STATUS,
    OFF_LAST_PRICE, OFF_OFI, OFF_PIC_REGIME, OFF_VELOCITY,
    OFF_MONO_WRITE, OFF_LEASE_COUNTER,
    # Day 2 offsets
    OFF_VPOC_LEVEL, OFF_EWMA_VOL, OFF_MSLE_SCORE, OFF_VOL_STATE,
    # Day 3 offsets
    OFF_SHADOW_STATE, OFF_ENTRY_PRICE, OFF_POSITION_SIZE,
    OFF_FAILED_PROBES, OFF_TRADE_LOCKED, OFF_SESSION_PNL,
    # Functions
    shm_write_state, shm_write_scorer, shm_write_risk, shm_read_state,
)


@pytest.fixture
def shm_buf():
    """Create a temporary SharedMemory segment for testing."""
    name = "test_shm_v3_layout"
    try:
        old = shared_memory.SharedMemory(name=name, create=False)
        old.close()
        old.unlink()
    except FileNotFoundError:
        pass

    shm = shared_memory.SharedMemory(name=name, create=True, size=SHM_SIZE)
    shm.buf[:TOTAL_SIZE] = b'\x00' * TOTAL_SIZE
    yield shm.buf
    shm.close()
    shm.unlink()


# ═══════════════════════════════════════════════════════════════════════════════
# TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestDay3LayoutConstants:
    def test_shadow_state_offset(self):
        assert OFF_SHADOW_STATE == 63

    def test_entry_price_offset(self):
        assert OFF_ENTRY_PRICE == 64

    def test_position_size_offset(self):
        assert OFF_POSITION_SIZE == 68

    def test_failed_probes_offset(self):
        assert OFF_FAILED_PROBES == 72

    def test_trade_locked_offset(self):
        assert OFF_TRADE_LOCKED == 73

    def test_session_pnl_offset(self):
        assert OFF_SESSION_PNL == 74

    def test_total_size_v3(self):
        # Day 4 extended TOTAL_SIZE to 100; Day 3's last field ends at 78
        assert TOTAL_SIZE >= 78

    def test_shm_has_headroom(self):
        # Day 8 consumed remaining headroom; SHM_SIZE == TOTAL_SIZE is valid
        assert SHM_SIZE >= TOTAL_SIZE


class TestNoOverlapWithDay1Day2:
    """Day 3 fields must not overlap with Day 1 or Day 2 fields."""

    def test_day1_field_ranges(self):
        """Day 1 occupies bytes 0–49."""
        day1_end = OFF_LEASE_COUNTER + 8  # lease_counter is 8 bytes starting at 42
        assert day1_end == 50
        assert OFF_SHADOW_STATE >= day1_end

    def test_day2_field_ranges(self):
        """Day 2 occupies bytes 50–62."""
        day2_end = OFF_VOL_STATE + 1  # vol_state is 1 byte at offset 62
        assert day2_end == 63
        assert OFF_SHADOW_STATE >= day2_end

    def test_day3_fields_no_overlap(self):
        """All Day 3 fields must be contiguous and non-overlapping."""
        fields = [
            (OFF_SHADOW_STATE, 1),
            (OFF_ENTRY_PRICE, 4),
            (OFF_POSITION_SIZE, 4),
            (OFF_FAILED_PROBES, 1),
            (OFF_TRADE_LOCKED, 1),
            (OFF_SESSION_PNL, 4),
        ]
        for i in range(len(fields) - 1):
            this_end = fields[i][0] + fields[i][1]
            next_start = fields[i + 1][0]
            assert this_end <= next_start, (
                f"Field at offset {fields[i][0]} (size {fields[i][1]}) "
                f"overlaps with field at offset {next_start}"
            )


class TestBackwardCompatibility:
    def test_day1_write_read_unchanged(self, shm_buf):
        """Day 1 fields still work after Day 3 additions."""
        state = {
            "timestamp_wall": 1234567890,
            "sequence_id": 42,
            "update_mask": 0x0F,
            "book_status": 0,
            "last_price": 65432.50,
            "ofi": 0.25,
            "pic_regime": 2,
            "velocity": -0.50,
        }
        shm_write_state(shm_buf, state, 999888777)
        read = shm_read_state(shm_buf)

        assert read["timestamp_wall"] == 1234567890
        assert read["sequence_id"] == 42
        assert read["update_mask"] == 0x0F
        assert read["book_status"] == 0
        assert abs(read["last_price"] - 65432.50) < 1.0
        assert abs(read["ofi"] - 0.25) < 0.01
        assert read["pic_regime"] == 2
        assert abs(read["velocity"] - (-0.50)) < 0.01

    def test_day2_fields_unchanged(self, shm_buf):
        """Day 2 fields still work after Day 3 additions."""
        shm_write_scorer(shm_buf, 65500.0, 0.00012, 78.5, 1)
        read = shm_read_state(shm_buf)
        assert abs(read["vpoc_level"] - 65500.0) < 1.0
        assert abs(read["ewma_vol"] - 0.00012) < 1e-6
        assert abs(read["msle_score"] - 78.5) < 0.5
        assert read["vol_state"] == 1

    def test_day1_offsets_unchanged(self):
        assert OFF_TIMESTAMP_WALL == 0
        assert OFF_SEQUENCE_ID == 8
        assert OFF_UPDATE_MASK == 16
        assert OFF_BOOK_STATUS == 20
        assert OFF_LAST_PRICE == 21
        assert OFF_OFI == 25
        assert OFF_PIC_REGIME == 29
        assert OFF_VELOCITY == 30
        assert OFF_MONO_WRITE == 34
        assert OFF_LEASE_COUNTER == 42

    def test_day2_offsets_unchanged(self):
        assert OFF_VPOC_LEVEL == 50
        assert OFF_EWMA_VOL == 54
        assert OFF_MSLE_SCORE == 58
        assert OFF_VOL_STATE == 62


class TestDay3FieldsRoundTrip:
    def test_write_read_shadow_state(self, shm_buf):
        for state in range(4):
            shm_write_risk(shm_buf, state, 0.0, 0.0, 0, 0, 0.0)
            read = shm_read_state(shm_buf)
            assert read["shadow_state"] == state

    def test_write_read_entry_price(self, shm_buf):
        shm_write_risk(shm_buf, 2, 65432.50, 0.001, 0, 0, 0.0)
        read = shm_read_state(shm_buf)
        assert abs(read["entry_price"] - 65432.50) < 1.0

    def test_write_read_position_size(self, shm_buf):
        shm_write_risk(shm_buf, 2, 65000.0, 0.005, 0, 0, 0.0)
        read = shm_read_state(shm_buf)
        assert abs(read["position_size"] - 0.005) < 1e-6

    def test_write_read_failed_probes(self, shm_buf):
        for probes in range(3):
            shm_write_risk(shm_buf, 0, 0.0, 0.0, probes, 0, 0.0)
            read = shm_read_state(shm_buf)
            assert read["failed_probes"] == probes

    def test_write_read_trade_locked(self, shm_buf):
        shm_write_risk(shm_buf, 0, 0.0, 0.0, 2, 1, 0.0)
        read = shm_read_state(shm_buf)
        assert read["trade_locked"] == 1

    def test_write_read_session_pnl(self, shm_buf):
        shm_write_risk(shm_buf, 0, 0.0, 0.0, 0, 0, -1.234)
        read = shm_read_state(shm_buf)
        assert abs(read["session_pnl"] - (-1.234)) < 0.01


class TestFieldIsolation:
    def test_day1_write_doesnt_touch_day3(self, shm_buf):
        shm_write_risk(shm_buf, 2, 65000.0, 0.001, 1, 1, -0.5)
        state = {
            "timestamp_wall": 999, "sequence_id": 1, "update_mask": 1,
            "book_status": 0, "last_price": 1.0, "ofi": 0.0,
            "pic_regime": 0, "velocity": 0.0,
        }
        shm_write_state(shm_buf, state, 0)
        read = shm_read_state(shm_buf)
        assert read["shadow_state"] == 2
        assert read["failed_probes"] == 1
        assert read["trade_locked"] == 1

    def test_day3_write_doesnt_touch_day1(self, shm_buf):
        state = {
            "timestamp_wall": 12345, "sequence_id": 42, "update_mask": 0x0F,
            "book_status": 0, "last_price": 65000.0, "ofi": 0.1,
            "pic_regime": 2, "velocity": -0.5,
        }
        shm_write_state(shm_buf, state, 999)
        shm_write_risk(shm_buf, 3, 64000.0, 0.01, 2, 1, -5.0)
        read = shm_read_state(shm_buf)
        assert read["timestamp_wall"] == 12345
        assert read["sequence_id"] == 42
        assert abs(read["last_price"] - 65000.0) < 1.0

    def test_day2_write_doesnt_touch_day3(self, shm_buf):
        shm_write_risk(shm_buf, 1, 65000.0, 0.005, 1, 0, -0.3)
        shm_write_scorer(shm_buf, 65500.0, 0.0001, 80.0, 1)
        read = shm_read_state(shm_buf)
        assert read["shadow_state"] == 1
        assert read["failed_probes"] == 1
        assert abs(read["session_pnl"] - (-0.3)) < 0.01
