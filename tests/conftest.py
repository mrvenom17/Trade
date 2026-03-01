"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Test Configuration (conftest.py)
═══════════════════════════════════════════════════════════════════════════════
Shared fixtures for Day 1 tests.
"""

import sys
import os
import struct
import pytest
from multiprocessing import shared_memory

# ── Make the python/ module importable ───────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from engine import (
    SHM_NAME,
    SHM_SIZE,
    TOTAL_SIZE,
    shm_write_state,
    shm_read_state,
    shm_read_lease_counter,
    shm_write_lease_counter,
    decode_market_state,
    build_execution_lease,
)


# ── Test SharedMemory name (isolated from prod) ─────────────────────────────
TEST_SHM_NAME = "msle_v2_test_shm"


@pytest.fixture
def shm_buffer():
    """Create a temporary SharedMemory segment for testing, cleaned up after."""
    # Clean up any stale test shm from previous crashed runs
    try:
        old = shared_memory.SharedMemory(name=TEST_SHM_NAME, create=False)
        old.close()
        old.unlink()
    except FileNotFoundError:
        pass

    shm = shared_memory.SharedMemory(name=TEST_SHM_NAME, create=True, size=SHM_SIZE)
    shm.buf[:TOTAL_SIZE] = b"\x00" * TOTAL_SIZE
    yield shm.buf
    shm.close()
    shm.unlink()


@pytest.fixture
def sample_market_state():
    """A valid MarketState dict with known values for testing."""
    return {
        "timestamp_wall": 1700000000000000000,  # ~2023 in nanoseconds
        "sequence_id": 42,
        "update_mask": 0x0F,
        "book_status": 0,  # OK
        "last_price": 100.2500,
        "ofi": 0.123456,
        "pic_regime": 1,  # CONTROLLED
        "velocity": -0.0500,
    }


@pytest.fixture
def sample_market_state_seq_gap():
    """A MarketState dict with SEQ_GAP book_status."""
    return {
        "timestamp_wall": 1700000001000000000,
        "sequence_id": 45,  # Jumped from 42, gap of 2
        "update_mask": 0x0F,
        "book_status": 1,  # SEQ_GAP
        "last_price": 100.3000,
        "ofi": -0.500000,
        "pic_regime": 2,  # BREAKOUT
        "velocity": 0.2500,
    }


@pytest.fixture
def zmq_context():
    """Provide a ZMQ context, terminated after test."""
    import zmq
    ctx = zmq.Context()
    yield ctx
    ctx.term()
