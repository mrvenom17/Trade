"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 1 Tests: Sequence Gap Detection
═══════════════════════════════════════════════════════════════════════════════
Tests the sequence gap detection logic that lives in the ZMQ Listener
(Process 1). We isolate the detection logic from the actual ZMQ transport
by testing the SharedMemory state transitions directly.
═══════════════════════════════════════════════════════════════════════════════
"""

import struct
import time
import pytest
from multiprocessing import shared_memory

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from engine import (
    SHM_SIZE,
    TOTAL_SIZE,
    OFF_BOOK_STATUS,
    OFF_SEQUENCE_ID,
    shm_write_state,
    shm_read_state,
)


TEST_SHM_NAME = "msle_test_seqgap"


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


def _make_state(seq_id: int, book_status: int = 0) -> dict:
    return {
        "timestamp_wall": int(time.time() * 1e9),
        "sequence_id": seq_id,
        "update_mask": 0x0F,
        "book_status": book_status,
        "last_price": 100.0,
        "ofi": 0.0,
        "pic_regime": 0,
        "velocity": 0.0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Gap Detection (simulates P1 logic)
# ═══════════════════════════════════════════════════════════════════════════════


def _simulate_listener_gap_check(last_seq: int, curr_seq: int) -> int:
    """
    Simulates the gap detection logic from zmq_listener_process.
    Returns the book_status that would be written to SharedMemory.
    """
    if last_seq is not None and curr_seq != last_seq + 1:
        return 1  # SEQ_GAP
    return 0  # OK


class TestSequenceGapDetection:
    """Tests for the sequence gap detection in the ZMQ Listener (P1)."""

    def test_consecutive_sequences_ok(self):
        """Consecutive seq IDs → book_status = OK."""
        assert _simulate_listener_gap_check(0, 1) == 0
        assert _simulate_listener_gap_check(1, 2) == 0
        assert _simulate_listener_gap_check(99, 100) == 0

    def test_gap_of_one_detected(self):
        """Skipping one seq ID → SEQ_GAP."""
        assert _simulate_listener_gap_check(5, 7) == 1

    def test_gap_of_many_detected(self):
        """Large seq gaps → SEQ_GAP."""
        assert _simulate_listener_gap_check(100, 200) == 1
        assert _simulate_listener_gap_check(0, 1000) == 1

    def test_first_message_no_gap(self):
        """First message (last_seq=None) should never trigger a gap."""
        assert _simulate_listener_gap_check(None, 0) == 0
        assert _simulate_listener_gap_check(None, 42) == 0

    def test_duplicate_sequence_is_gap(self):
        """Same seq ID received twice → SEQ_GAP (not consecutive)."""
        assert _simulate_listener_gap_check(5, 5) == 1

    def test_backward_sequence_is_gap(self):
        """Out-of-order (backward) seq ID → SEQ_GAP."""
        assert _simulate_listener_gap_check(10, 8) == 1

    def test_gap_written_to_shm(self, shm):
        """When a gap is detected, book_status in SharedMemory must be SEQ_GAP."""
        state = _make_state(seq_id=10, book_status=1)  # SEQ_GAP
        shm_write_state(shm.buf, state, time.monotonic_ns())
        result = shm_read_state(shm.buf)
        assert result["book_status"] == 1

    def test_ok_after_gap_recovery(self, shm):
        """If sequences become consecutive again, book_status returns to OK."""
        # First write with gap
        state_gap = _make_state(seq_id=10, book_status=1)
        shm_write_state(shm.buf, state_gap, time.monotonic_ns())
        assert shm_read_state(shm.buf)["book_status"] == 1

        # Then write with OK (consecutive resumed)
        state_ok = _make_state(seq_id=11, book_status=0)
        shm_write_state(shm.buf, state_ok, time.monotonic_ns())
        assert shm_read_state(shm.buf)["book_status"] == 0

    def test_chaos_drop_seq_pattern(self):
        """Simulate the C++ --drop-seq pattern: seq jumps by 2 (5% of the time)."""
        # Normal: 0, 1, 2, 3 → then chaos injects 5 (skipping 4)
        last = 3
        chaos_seq = 5  # Skipped 4
        assert _simulate_listener_gap_check(last, chaos_seq) == 1  # Detected

    def test_rapid_gaps_all_detected(self):
        """Multiple rapid gaps must all be flagged."""
        sequences = [0, 1, 3, 4, 7, 8, 8, 10]  # Gaps at 3, 7, 8(dup), 10
        expected =  [0, 0, 1, 0, 1, 0, 1, 1]  # None for first, then checks

        results = []
        last = None
        for seq in sequences:
            status = _simulate_listener_gap_check(last, seq)
            results.append(status)
            last = seq

        assert results == expected
