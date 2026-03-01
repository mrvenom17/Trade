"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 1 Tests: SharedMemory Layout & Integrity
═══════════════════════════════════════════════════════════════════════════════
Tests the SharedMemory struct layout, write/read round-trip, lease counter,
and data isolation guarantees.
═══════════════════════════════════════════════════════════════════════════════
"""

import math
import struct
import time
import pytest
from multiprocessing import shared_memory

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from engine import (
    SHM_SIZE,
    TOTAL_SIZE,
    OFF_TIMESTAMP_WALL,
    OFF_SEQUENCE_ID,
    OFF_UPDATE_MASK,
    OFF_BOOK_STATUS,
    OFF_LAST_PRICE,
    OFF_OFI,
    OFF_PIC_REGIME,
    OFF_VELOCITY,
    OFF_MONO_WRITE,
    OFF_LEASE_COUNTER,
    shm_write_state,
    shm_read_state,
    shm_read_lease_counter,
    shm_write_lease_counter,
)

# Test SHM name — isolated from production
TEST_SHM_NAME = "msle_test_shm_layout"


@pytest.fixture
def shm():
    """Create a temporary SharedMemory segment for testing."""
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


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: Layout Constants
# ═══════════════════════════════════════════════════════════════════════════════


class TestLayoutConstants:
    """Verify the SharedMemory struct offsets are non-overlapping and ordered."""

    def test_offsets_are_ascending(self):
        """Field offsets must increase monotonically."""
        offsets = [
            OFF_TIMESTAMP_WALL,
            OFF_SEQUENCE_ID,
            OFF_UPDATE_MASK,
            OFF_BOOK_STATUS,
            OFF_LAST_PRICE,
            OFF_OFI,
            OFF_PIC_REGIME,
            OFF_VELOCITY,
            OFF_MONO_WRITE,
            OFF_LEASE_COUNTER,
        ]
        for i in range(1, len(offsets)):
            assert offsets[i] > offsets[i - 1], (
                f"Offset {i} ({offsets[i]}) must be > offset {i-1} ({offsets[i-1]})"
            )

    def test_total_size_fits_in_shm(self):
        """Total struct size must fit within SHM_SIZE."""
        assert TOTAL_SIZE <= SHM_SIZE

    def test_lease_counter_end_within_total(self):
        """Lease counter (uint64 = 8 bytes) must end at or before TOTAL_SIZE."""
        assert OFF_LEASE_COUNTER + 8 <= TOTAL_SIZE

    def test_no_field_overlap(self):
        """Verify no two fields overlap in memory."""
        # (offset, size) for each field
        fields = [
            (OFF_TIMESTAMP_WALL, 8),   # uint64
            (OFF_SEQUENCE_ID, 8),      # uint64
            (OFF_UPDATE_MASK, 4),      # uint32
            (OFF_BOOK_STATUS, 1),      # uint8
            (OFF_LAST_PRICE, 4),       # float32
            (OFF_OFI, 4),             # float32
            (OFF_PIC_REGIME, 1),       # uint8
            (OFF_VELOCITY, 4),         # float32
            (OFF_MONO_WRITE, 8),       # uint64
            (OFF_LEASE_COUNTER, 8),    # uint64
        ]
        for i in range(len(fields)):
            start_i, size_i = fields[i]
            end_i = start_i + size_i
            for j in range(i + 1, len(fields)):
                start_j, size_j = fields[j]
                end_j = start_j + size_j
                assert end_i <= start_j or end_j <= start_i, (
                    f"Fields {i} [{start_i}:{end_i}] and {j} [{start_j}:{end_j}] overlap"
                )


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: Write / Read Round-Trip
# ═══════════════════════════════════════════════════════════════════════════════


class TestSharedMemoryRoundTrip:
    """Tests for shm_write_state() → shm_read_state() fidelity."""

    def test_basic_write_read(self, shm):
        """Write a state and read it back — all fields must match."""
        state = {
            "timestamp_wall": 1700000000000000000,
            "sequence_id": 100,
            "update_mask": 0x0F,
            "book_status": 0,
            "last_price": 100.5,
            "ofi": 0.25,
            "pic_regime": 2,
            "velocity": -0.1,
        }
        mono = time.monotonic_ns()
        shm_write_state(shm.buf, state, mono)
        result = shm_read_state(shm.buf)

        assert result["timestamp_wall"] == state["timestamp_wall"]
        assert result["sequence_id"] == state["sequence_id"]
        assert result["update_mask"] == state["update_mask"]
        assert result["book_status"] == state["book_status"]
        assert abs(result["last_price"] - state["last_price"]) < 1e-4
        assert abs(result["ofi"] - state["ofi"]) < 1e-6
        assert result["pic_regime"] == state["pic_regime"]
        assert abs(result["velocity"] - state["velocity"]) < 1e-6
        assert result["mono_write_ns"] == mono

    def test_nan_ofi_becomes_none(self, shm):
        """NaN OFI in SharedMemory must be read as None (Python sentinel)."""
        state = {
            "timestamp_wall": 0,
            "sequence_id": 1,
            "update_mask": 0x02,
            "book_status": 0,
            "last_price": 50.0,
            "ofi": float("nan"),
            "pic_regime": 0,
            "velocity": 0.0,
        }
        shm_write_state(shm.buf, state, 0)
        result = shm_read_state(shm.buf)
        assert result["ofi"] is None, "NaN OFI should be read as None"

    def test_overwrite_preserves_latest(self, shm):
        """Writing twice must leave only the latest state."""
        state1 = {
            "timestamp_wall": 100,
            "sequence_id": 1,
            "update_mask": 0x01,
            "book_status": 0,
            "last_price": 50.0,
            "ofi": 0.1,
            "pic_regime": 0,
            "velocity": 0.0,
        }
        state2 = {
            "timestamp_wall": 200,
            "sequence_id": 2,
            "update_mask": 0x0F,
            "book_status": 1,
            "last_price": 75.0,
            "ofi": -0.5,
            "pic_regime": 3,
            "velocity": 0.3,
        }
        shm_write_state(shm.buf, state1, 100)
        shm_write_state(shm.buf, state2, 200)
        result = shm_read_state(shm.buf)

        assert result["sequence_id"] == 2
        assert result["book_status"] == 1
        assert abs(result["last_price"] - 75.0) < 1e-4

    def test_zero_initialized_read(self, shm):
        """Reading zero-initialized SharedMemory must return sane defaults."""
        result = shm_read_state(shm.buf)
        assert result["timestamp_wall"] == 0
        assert result["sequence_id"] == 0
        assert result["book_status"] == 0
        assert result["last_price"] == 0.0
        assert result["ofi"] == 0.0
        assert result["velocity"] == 0.0

    def test_all_book_statuses_in_shm(self, shm):
        """Verify all BookStatus values survive the SharedMemory round-trip."""
        for status in [0, 1, 2, 3]:
            state = {
                "timestamp_wall": 0,
                "sequence_id": 0,
                "update_mask": 0,
                "book_status": status,
                "last_price": 0.0,
                "ofi": 0.0,
                "pic_regime": 0,
                "velocity": 0.0,
            }
            shm_write_state(shm.buf, state, 0)
            result = shm_read_state(shm.buf)
            assert result["book_status"] == status


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: Lease Counter
# ═══════════════════════════════════════════════════════════════════════════════


class TestLeaseCounter:
    """Tests for the SharedMemory lease_id counter."""

    def test_initial_value_is_zero(self, shm):
        """Lease counter must be 0 after zero-initialization."""
        assert shm_read_lease_counter(shm.buf) == 0

    def test_increment(self, shm):
        """Incrementing the lease counter must persist."""
        shm_write_lease_counter(shm.buf, 1)
        assert shm_read_lease_counter(shm.buf) == 1

        shm_write_lease_counter(shm.buf, 2)
        assert shm_read_lease_counter(shm.buf) == 2

    def test_large_lease_id(self, shm):
        """Large lease IDs must be handled without overflow."""
        big_id = 2**60
        shm_write_lease_counter(shm.buf, big_id)
        assert shm_read_lease_counter(shm.buf) == big_id

    def test_counter_independent_of_state(self, shm):
        """Writing state must NOT clobber the lease counter."""
        shm_write_lease_counter(shm.buf, 42)

        state = {
            "timestamp_wall": 999,
            "sequence_id": 999,
            "update_mask": 0xFF,
            "book_status": 3,
            "last_price": 200.0,
            "ofi": 1.0,
            "pic_regime": 3,
            "velocity": 1.0,
        }
        shm_write_state(shm.buf, state, 999)

        # Lease counter must survive the state write
        assert shm_read_lease_counter(shm.buf) == 42
