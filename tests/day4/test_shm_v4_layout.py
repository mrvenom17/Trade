"""
═══════════════════════════════════════════════════════════════════════════════
Day 4 Tests: SharedMemory v4 Layout
═══════════════════════════════════════════════════════════════════════════════
Verifies Day 4 field offsets, backward compatibility with Day 1/2/3,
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
    # Day 4 offsets
    OFF_REGIME, OFF_EFFICIENCY_RATIO, OFF_TOD_SESSION,
    OFF_TRAILING_STOP, OFF_VALUE_AREA_HIGH, OFF_VALUE_AREA_LOW,
    OFF_VOLUME_VELOCITY,
    # Functions
    shm_write_state, shm_write_scorer, shm_write_risk,
    shm_write_regime, shm_read_state,
)


@pytest.fixture
def shm_buf():
    name = "test_shm_v4_layout"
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


class TestDay4LayoutConstants:
    def test_regime_offset(self):
        assert OFF_REGIME == 78

    def test_efficiency_ratio_offset(self):
        assert OFF_EFFICIENCY_RATIO == 79

    def test_tod_session_offset(self):
        assert OFF_TOD_SESSION == 83

    def test_trailing_stop_offset(self):
        assert OFF_TRAILING_STOP == 84

    def test_value_area_high_offset(self):
        assert OFF_VALUE_AREA_HIGH == 88

    def test_value_area_low_offset(self):
        assert OFF_VALUE_AREA_LOW == 92

    def test_volume_velocity_offset(self):
        assert OFF_VOLUME_VELOCITY == 96

    def test_total_size_v4(self):
        # Days 5-8 extended TOTAL_SIZE beyond 100; Day 4 fields occupy bytes 78-99
        assert TOTAL_SIZE >= 100

    def test_shm_has_headroom(self):
        # Day 8 consumed remaining headroom; SHM_SIZE == TOTAL_SIZE is valid
        assert SHM_SIZE >= TOTAL_SIZE


class TestNoOverlapWithDay3:
    def test_day3_ends_at_78(self):
        day3_end = OFF_SESSION_PNL + 4  # float32 at 74
        assert day3_end == 78
        assert OFF_REGIME >= day3_end

    def test_day4_fields_no_overlap(self):
        fields = [
            (OFF_REGIME, 1),
            (OFF_EFFICIENCY_RATIO, 4),
            (OFF_TOD_SESSION, 1),
            (OFF_TRAILING_STOP, 4),
            (OFF_VALUE_AREA_HIGH, 4),
            (OFF_VALUE_AREA_LOW, 4),
            (OFF_VOLUME_VELOCITY, 4),
        ]
        for i in range(len(fields) - 1):
            this_end = fields[i][0] + fields[i][1]
            next_start = fields[i + 1][0]
            assert this_end <= next_start, (
                f"Field at offset {fields[i][0]} (size {fields[i][1]}) "
                f"overlaps with field at offset {next_start}"
            )

    def test_day4_end_equals_total(self):
        # Day 4 fields end at byte 100; later days extend TOTAL_SIZE further
        day4_end = OFF_VOLUME_VELOCITY + 4
        assert day4_end == 100
        assert day4_end <= TOTAL_SIZE


class TestBackwardCompatibilityV4:
    def test_day1_offsets_unchanged(self):
        assert OFF_TIMESTAMP_WALL == 0
        assert OFF_SEQUENCE_ID == 8
        assert OFF_LAST_PRICE == 21
        assert OFF_MONO_WRITE == 34
        assert OFF_LEASE_COUNTER == 42

    def test_day2_offsets_unchanged(self):
        assert OFF_VPOC_LEVEL == 50
        assert OFF_EWMA_VOL == 54
        assert OFF_MSLE_SCORE == 58
        assert OFF_VOL_STATE == 62

    def test_day3_offsets_unchanged(self):
        assert OFF_SHADOW_STATE == 63
        assert OFF_ENTRY_PRICE == 64
        assert OFF_POSITION_SIZE == 68
        assert OFF_FAILED_PROBES == 72
        assert OFF_TRADE_LOCKED == 73
        assert OFF_SESSION_PNL == 74

    def test_day1_round_trip(self, shm_buf):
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
        assert abs(read["last_price"] - 65432.50) < 1.0

    def test_day2_round_trip(self, shm_buf):
        shm_write_scorer(shm_buf, 65500.0, 0.00012, 78.5, 1)
        read = shm_read_state(shm_buf)
        assert abs(read["vpoc_level"] - 65500.0) < 1.0
        assert read["vol_state"] == 1

    def test_day3_round_trip(self, shm_buf):
        shm_write_risk(shm_buf, 2, 65000.0, 0.001, 1, 0, -0.5)
        read = shm_read_state(shm_buf)
        assert read["shadow_state"] == 2
        assert read["failed_probes"] == 1


class TestDay4FieldsRoundTrip:
    def test_write_read_regime(self, shm_buf):
        for regime in range(4):
            shm_write_regime(shm_buf, regime, 0.5, 0, 0.0, 0.0, 0.0, 0.0)
            read = shm_read_state(shm_buf)
            assert read["regime"] == regime

    def test_write_read_efficiency_ratio(self, shm_buf):
        shm_write_regime(shm_buf, 0, 0.789, 0, 0.0, 0.0, 0.0, 0.0)
        read = shm_read_state(shm_buf)
        assert abs(read["efficiency_ratio"] - 0.789) < 0.01

    def test_write_read_tod_session(self, shm_buf):
        for tod in range(3):
            shm_write_regime(shm_buf, 0, 0.0, tod, 0.0, 0.0, 0.0, 0.0)
            read = shm_read_state(shm_buf)
            assert read["tod_session"] == tod

    def test_write_read_trailing_stop(self, shm_buf):
        shm_write_regime(shm_buf, 0, 0.0, 0, 64995.0, 0.0, 0.0, 0.0)
        read = shm_read_state(shm_buf)
        assert abs(read["trailing_stop"] - 64995.0) < 1.0

    def test_write_read_value_area_high(self, shm_buf):
        shm_write_regime(shm_buf, 0, 0.0, 0, 0.0, 65500.0, 0.0, 0.0)
        read = shm_read_state(shm_buf)
        assert abs(read["value_area_high"] - 65500.0) < 1.0

    def test_write_read_value_area_low(self, shm_buf):
        shm_write_regime(shm_buf, 0, 0.0, 0, 0.0, 0.0, 64500.0, 0.0)
        read = shm_read_state(shm_buf)
        assert abs(read["value_area_low"] - 64500.0) < 1.0

    def test_write_read_volume_velocity(self, shm_buf):
        shm_write_regime(shm_buf, 0, 0.0, 0, 0.0, 0.0, 0.0, 0.123)
        read = shm_read_state(shm_buf)
        assert abs(read["volume_velocity"] - 0.123) < 0.01


class TestFieldIsolationV4:
    def test_day4_write_doesnt_touch_day3(self, shm_buf):
        shm_write_risk(shm_buf, 2, 65000.0, 0.001, 1, 1, -0.5)
        shm_write_regime(shm_buf, 0, 0.5, 0, 64995.0, 65500.0, 64500.0, 0.1)
        read = shm_read_state(shm_buf)
        assert read["shadow_state"] == 2
        assert read["failed_probes"] == 1
        assert read["trade_locked"] == 1

    def test_day3_write_doesnt_touch_day4(self, shm_buf):
        shm_write_regime(shm_buf, 0, 0.789, 1, 64995.0, 65500.0, 64500.0, 0.1)
        shm_write_risk(shm_buf, 3, 64000.0, 0.01, 2, 1, -5.0)
        read = shm_read_state(shm_buf)
        assert read["regime"] == 0
        assert abs(read["efficiency_ratio"] - 0.789) < 0.01
        assert read["tod_session"] == 1
        assert abs(read["trailing_stop"] - 64995.0) < 1.0

    def test_day1_write_doesnt_touch_day4(self, shm_buf):
        shm_write_regime(shm_buf, 1, 0.5, 2, 64995.0, 0.0, 0.0, 0.0)
        state = {
            "timestamp_wall": 999, "sequence_id": 1, "update_mask": 1,
            "book_status": 0, "last_price": 1.0, "ofi": 0.0,
            "pic_regime": 0, "velocity": 0.0,
        }
        shm_write_state(shm_buf, state, 0)
        read = shm_read_state(shm_buf)
        assert read["regime"] == 1
        assert read["tod_session"] == 2
