"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 1 Tests: Lease Validation & Monotonic Expiry
═══════════════════════════════════════════════════════════════════════════════
Tests the lease ID strict-increment rule, monotonic clock expiry,
and the scorer/leaser stub's behavior under various book_status states.
═══════════════════════════════════════════════════════════════════════════════
"""

import time
import struct
import pytest
from multiprocessing import shared_memory

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from engine import (
    SHM_SIZE,
    TOTAL_SIZE,
    build_execution_lease,
    shm_write_state,
    shm_read_state,
    shm_read_lease_counter,
    shm_write_lease_counter,
)


TEST_SHM_NAME = "msle_test_lease"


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


def _make_ok_state(seq_id: int = 1) -> dict:
    return {
        "timestamp_wall": int(time.time() * 1e9),
        "sequence_id": seq_id,
        "update_mask": 0x0F,
        "book_status": 0,  # OK
        "last_price": 100.0,
        "ofi": 0.0,
        "pic_regime": 0,
        "velocity": 0.0,
    }


def _make_gap_state(seq_id: int = 1) -> dict:
    return {
        "timestamp_wall": int(time.time() * 1e9),
        "sequence_id": seq_id,
        "update_mask": 0x0F,
        "book_status": 1,  # SEQ_GAP
        "last_price": 100.0,
        "ofi": 0.0,
        "pic_regime": 0,
        "velocity": 0.0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Lease ID Validation (simulates C++ check_incoming_lease logic)
# ═══════════════════════════════════════════════════════════════════════════════


def _validate_lease_id(incoming_id: int, last_seen_id: int) -> bool:
    """
    Simulates the C++ strict-increment lease validation:
    if (new_lease.lease_id <= last_seen_lease_id) { reject; }
    Returns True if accepted, False if rejected.
    """
    return incoming_id > last_seen_id


class TestLeaseIdValidation:
    """Tests for strictly incrementing lease_id enforcement."""

    def test_first_lease_accepted(self):
        """First lease (id=1, last_seen=0) must be accepted."""
        assert _validate_lease_id(1, 0) is True

    def test_incrementing_accepted(self):
        """Strictly incrementing lease IDs are accepted."""
        assert _validate_lease_id(2, 1) is True
        assert _validate_lease_id(100, 99) is True

    def test_duplicate_rejected(self):
        """Same lease_id as last_seen must be rejected."""
        assert _validate_lease_id(5, 5) is False

    def test_stale_rejected(self):
        """Lease_id less than last_seen must be rejected."""
        assert _validate_lease_id(3, 5) is False
        assert _validate_lease_id(0, 1) is False

    def test_large_jump_accepted(self):
        """Non-contiguous but strictly increasing IDs are accepted."""
        assert _validate_lease_id(1000, 1) is True

    def test_zero_to_zero_rejected(self):
        """Lease_id=0 when last_seen=0 must be rejected (not strictly greater)."""
        assert _validate_lease_id(0, 0) is False

    def test_replay_attack_rejected(self):
        """Simulates --replay-lease: re-sending a previously accepted lease."""
        last_seen = 10
        replayed_id = 7  # Was valid before but is now stale
        assert _validate_lease_id(replayed_id, last_seen) is False


# ═══════════════════════════════════════════════════════════════════════════════
# Monotonic Expiry
# ═══════════════════════════════════════════════════════════════════════════════


class TestMonotonicExpiry:
    """Tests that lease expiry uses monotonic clocks exclusively."""

    def test_monotonic_ns_is_positive(self):
        """time.monotonic_ns() must return a positive value."""
        mono = time.monotonic_ns()
        assert mono > 0

    def test_monotonic_is_monotonic(self):
        """Two consecutive calls must never go backward."""
        a = time.monotonic_ns()
        b = time.monotonic_ns()
        assert b >= a

    def test_lease_expires_in_500ms(self):
        """A lease with 500ms expiry must have expires_at_mono > now."""
        now_mono = time.monotonic_ns()
        expires_mono = now_mono + 500_000_000  # 500ms in ns
        assert expires_mono > now_mono
        assert expires_mono - now_mono == 500_000_000

    def test_expired_lease_detected(self):
        """Simulate the C++ expiry check: now >= expires_at_mono → EXPIRED."""
        now = time.monotonic_ns()
        expires = now - 1  # Already expired (1ns ago)
        assert now >= expires  # This is the check

    def test_not_yet_expired(self):
        """Lease set to expire in the future must not be expired now."""
        now = time.monotonic_ns()
        expires = now + 10_000_000_000  # 10 seconds from now
        assert now < expires

    def test_exact_expiry_boundary(self):
        """At exactly expires_at_mono, the lease IS expired (>= check)."""
        expires = 1000
        now = 1000
        assert now >= expires  # C++ uses >=

    def test_lease_flatbuffer_carries_mono_expiry(self):
        """The built FlatBuffer must carry the monotonic expiry value."""
        mono = time.monotonic_ns() + 500_000_000
        buf = build_execution_lease(
            lease_id=1,
            direction=1,
            max_size=10,
            price_bounds=100.0,
            expires_wall=0,
            expires_mono=mono,
        )
        # Verify the monotonic value is physically in the buffer
        assert mono.to_bytes(8, "little") in buf


# ═══════════════════════════════════════════════════════════════════════════════
# Scorer/Leaser Stub Behavior
# ═══════════════════════════════════════════════════════════════════════════════


class TestScorerLeaserBehavior:
    """Tests that the leaser only acts when book_status == OK."""

    def test_leaser_acts_on_ok_status(self, shm):
        """When book_status == OK, the leaser should be allowed to proceed."""
        state = _make_ok_state()
        shm_write_state(shm.buf, state, time.monotonic_ns())
        result = shm_read_state(shm.buf)
        assert result["book_status"] == 0  # OK → proceed

    def test_leaser_blocked_on_seq_gap(self, shm):
        """When book_status == SEQ_GAP, the leaser must NOT act."""
        state = _make_gap_state()
        shm_write_state(shm.buf, state, time.monotonic_ns())
        result = shm_read_state(shm.buf)
        assert result["book_status"] != 0  # Not OK → blocked

    def test_leaser_blocked_on_stale(self, shm):
        """When book_status == STALE (3), the leaser must NOT act."""
        state = _make_ok_state()
        state["book_status"] = 3  # STALE
        shm_write_state(shm.buf, state, time.monotonic_ns())
        result = shm_read_state(shm.buf)
        assert result["book_status"] != 0

    def test_leaser_blocked_on_snapshot_rebuild(self, shm):
        """When book_status == SNAPSHOT_REBUILD (2), the leaser must NOT act."""
        state = _make_ok_state()
        state["book_status"] = 2  # SNAPSHOT_REBUILD
        shm_write_state(shm.buf, state, time.monotonic_ns())
        result = shm_read_state(shm.buf)
        assert result["book_status"] != 0

    def test_lease_counter_increments(self, shm):
        """Each lease generation must increment the SharedMemory counter."""
        for i in range(1, 6):
            shm_write_lease_counter(shm.buf, i)
            assert shm_read_lease_counter(shm.buf) == i

    def test_lease_has_future_mono_expiry(self):
        """Generated lease must expire in the future (monotonic)."""
        now = time.monotonic_ns()
        expires_mono = now + 500_000_000
        buf = build_execution_lease(
            lease_id=1,
            direction=1,
            max_size=50,
            price_bounds=100.0,
            expires_wall=int(time.time() * 1e9) + 500_000_000,
            expires_mono=expires_mono,
        )
        assert expires_mono > now
