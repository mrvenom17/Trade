"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 2 Tests: SharedMemory v2 Layout
═══════════════════════════════════════════════════════════════════════════════
Tests backward compatibility with Day 1 fields and new Day 2 fields.
═══════════════════════════════════════════════════════════════════════════════
"""

import struct
import time
import math
import pytest
from multiprocessing import shared_memory

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from engine import (
    SHM_SIZE,
    TOTAL_SIZE,
    OFF_TIMESTAMP_WALL, OFF_SEQUENCE_ID, OFF_UPDATE_MASK,
    OFF_BOOK_STATUS, OFF_LAST_PRICE, OFF_OFI,
    OFF_PIC_REGIME, OFF_VELOCITY, OFF_MONO_WRITE, OFF_LEASE_COUNTER,
    OFF_VPOC_LEVEL, OFF_EWMA_VOL, OFF_MSLE_SCORE, OFF_VOL_STATE,
    shm_write_state, shm_write_scorer, shm_read_state,
    shm_read_lease_counter, shm_write_lease_counter,
)


TEST_SHM_NAME = "msle_test_v2_layout"


@pytest.fixture
def shm():
    try:
        old = shared_memory.SharedMemory(name=TEST_SHM_NAME, create=False)
        old.close()
        old.unlink()
    except FileNotFoundError:
        pass
    sm = shared_memory.SharedMemory(name=TEST_SHM_NAME, create=True, size=SHM_SIZE)
    sm.buf[:TOTAL_SIZE] = b"\x00" * TOTAL_SIZE
    yield sm
    sm.close()
    sm.unlink()


def _make_day1_state() -> dict:
    return {
        "timestamp_wall": int(time.time() * 1e9),
        "sequence_id": 42,
        "update_mask": 0x0F,
        "book_status": 0,
        "last_price": 97234.56,
        "ofi": 0.123,
        "pic_regime": 2,
        "velocity": -0.05,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# New Day 2 Offsets
# ═══════════════════════════════════════════════════════════════════════════════


class TestDay2LayoutConstants:
    """Tests for the new SharedMemory v2 offsets."""

    def test_vpoc_offset(self):
        """VPOC starts immediately after Day 1 TOTAL_SIZE."""
        assert OFF_VPOC_LEVEL == 50

    def test_ewma_vol_offset(self):
        """EWMA vol at offset 54 (vpoc + 4 bytes float)."""
        assert OFF_EWMA_VOL == 54

    def test_msle_score_offset(self):
        """MSLE score at offset 58."""
        assert OFF_MSLE_SCORE == 58

    def test_vol_state_offset(self):
        """vol_state at offset 62."""
        assert OFF_VOL_STATE == 62

    def test_total_size_v2(self):
        """Total struct size is 63 bytes."""
        # Day 3 extended TOTAL_SIZE to 78; Day 2's last field ends at 63
        assert TOTAL_SIZE >= 63

    def test_shm_size_has_headroom(self):
        """SHM_SIZE >= TOTAL_SIZE (Day 8 consumed remaining headroom)."""
        assert SHM_SIZE >= TOTAL_SIZE

    def test_no_overlap_with_day1(self):
        """Day 2 fields must not overlap Day 1 fields."""
        day1_end = 50  # Day 1 TOTAL_SIZE was 50
        assert OFF_VPOC_LEVEL >= day1_end
        assert OFF_EWMA_VOL >= day1_end
        assert OFF_MSLE_SCORE >= day1_end
        assert OFF_VOL_STATE >= day1_end

    def test_day2_fields_no_overlap(self):
        """Day 2 fields must not overlap each other."""
        fields = [
            (OFF_VPOC_LEVEL, 4),   # float32
            (OFF_EWMA_VOL, 4),     # float32
            (OFF_MSLE_SCORE, 4),   # float32
            (OFF_VOL_STATE, 1),    # uint8
        ]
        for i, (off_a, sz_a) in enumerate(fields):
            for j, (off_b, sz_b) in enumerate(fields):
                if i >= j:
                    continue
                assert off_a + sz_a <= off_b or off_b + sz_b <= off_a, \
                    f"Fields at {off_a} and {off_b} overlap"


# ═══════════════════════════════════════════════════════════════════════════════
# Backward Compatibility
# ═══════════════════════════════════════════════════════════════════════════════


class TestBackwardCompatibility:
    """Day 1 writes must still work correctly with Day 2 layout."""

    def test_day1_write_read_unchanged(self, shm):
        """Day 1 state write/read still works."""
        state = _make_day1_state()
        shm_write_state(shm.buf, state, time.monotonic_ns())
        result = shm_read_state(shm.buf)

        assert result["sequence_id"] == 42
        assert abs(result["last_price"] - 97234.56) < 0.01
        assert result["pic_regime"] == 2

    def test_day1_offsets_unchanged(self):
        """Day 1 offsets must not have changed."""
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

    def test_lease_counter_still_works(self, shm):
        """Lease counter read/write unchanged."""
        shm_write_lease_counter(shm.buf, 999)
        assert shm_read_lease_counter(shm.buf) == 999


# ═══════════════════════════════════════════════════════════════════════════════
# Day 2 Fields Round-trip
# ═══════════════════════════════════════════════════════════════════════════════


class TestDay2FieldsRoundTrip:
    """Tests for writing and reading Day 2 scorer fields."""

    def test_write_read_vpoc(self, shm):
        """VPOC level round-trips through SharedMemory."""
        shm_write_scorer(shm.buf, vpoc=97230.0, ewma_vol=0.0, msle_score=0.0, vol_state=0)
        result = shm_read_state(shm.buf)
        assert abs(result["vpoc_level"] - 97230.0) < 0.1

    def test_write_read_ewma_vol(self, shm):
        """EWMA volatility round-trips."""
        shm_write_scorer(shm.buf, vpoc=0.0, ewma_vol=0.001234, msle_score=0.0, vol_state=0)
        result = shm_read_state(shm.buf)
        assert abs(result["ewma_vol"] - 0.001234) < 1e-6

    def test_write_read_msle_score(self, shm):
        """MSLE score round-trips."""
        shm_write_scorer(shm.buf, vpoc=0.0, ewma_vol=0.0, msle_score=82.5, vol_state=0)
        result = shm_read_state(shm.buf)
        assert abs(result["msle_score"] - 82.5) < 0.01

    def test_write_read_vol_state_expanding(self, shm):
        """vol_state = 1 (EXPANDING) round-trips."""
        shm_write_scorer(shm.buf, vpoc=0.0, ewma_vol=0.0, msle_score=0.0, vol_state=1)
        result = shm_read_state(shm.buf)
        assert result["vol_state"] == 1

    def test_write_read_vol_state_compressing(self, shm):
        """vol_state = 0 (COMPRESSING) round-trips."""
        shm_write_scorer(shm.buf, vpoc=0.0, ewma_vol=0.0, msle_score=0.0, vol_state=0)
        result = shm_read_state(shm.buf)
        assert result["vol_state"] == 0

    def test_full_round_trip(self, shm):
        """All Day 2 fields in one write/read cycle."""
        shm_write_scorer(shm.buf, vpoc=97230.0, ewma_vol=0.00567, msle_score=78.3, vol_state=1)
        result = shm_read_state(shm.buf)
        assert abs(result["vpoc_level"] - 97230.0) < 0.1
        assert abs(result["ewma_vol"] - 0.00567) < 1e-5
        assert abs(result["msle_score"] - 78.3) < 0.1
        assert result["vol_state"] == 1


# ═══════════════════════════════════════════════════════════════════════════════
# Isolation: Day 1 writes don't corrupt Day 2 fields
# ═══════════════════════════════════════════════════════════════════════════════


class TestFieldIsolation:
    """Day 1 and Day 2 writes must not interfere."""

    def test_day1_write_doesnt_touch_day2(self, shm):
        """Writing Day 1 state must not alter Day 2 scorer fields."""
        # First write Day 2 fields
        shm_write_scorer(shm.buf, vpoc=97230.0, ewma_vol=0.001, msle_score=80.0, vol_state=1)

        # Then write Day 1 state
        state = _make_day1_state()
        shm_write_state(shm.buf, state, time.monotonic_ns())

        # Day 2 fields must be preserved
        result = shm_read_state(shm.buf)
        assert abs(result["vpoc_level"] - 97230.0) < 0.1
        assert abs(result["msle_score"] - 80.0) < 0.1

    def test_day2_write_doesnt_touch_day1(self, shm):
        """Writing Day 2 scorer fields must not alter Day 1 state."""
        # First write Day 1 state
        state = _make_day1_state()
        shm_write_state(shm.buf, state, time.monotonic_ns())

        # Then write Day 2 fields
        shm_write_scorer(shm.buf, vpoc=97230.0, ewma_vol=0.001, msle_score=80.0, vol_state=1)

        # Day 1 fields must be preserved
        result = shm_read_state(shm.buf)
        assert result["sequence_id"] == 42
        assert abs(result["last_price"] - 97234.56) < 0.01
        assert result["pic_regime"] == 2
