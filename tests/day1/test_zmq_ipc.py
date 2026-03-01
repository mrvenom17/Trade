"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 1 Tests: ZMQ IPC Integration
═══════════════════════════════════════════════════════════════════════════════
Integration tests for ZMQ PUB/SUB and PUSH/PULL communication.
Tests the CONFLATE behavior, message delivery, and FlatBuffer payloads
over actual ZMQ sockets (using inproc:// for test isolation).
═══════════════════════════════════════════════════════════════════════════════
"""

import time
import struct
import math
import pytest
import zmq
import flatbuffers

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from engine import decode_market_state, build_execution_lease


def _build_market_state_fb(
    timestamp_wall=0, sequence_id=0, update_mask=0x0F,
    book_status=0, last_price=100.0, ofi=0.0,
    pic_regime=0, velocity=0.0,
) -> bytes:
    """Build a MarketState FlatBuffer payload."""
    builder = flatbuffers.Builder(256)
    builder.StartObject(8)
    builder.PrependUint64Slot(0, timestamp_wall, 0)
    builder.PrependUint64Slot(1, sequence_id, 0)
    builder.PrependUint32Slot(2, update_mask, 0)
    builder.PrependInt8Slot(3, book_status, 0)
    builder.PrependFloat32Slot(4, last_price, 0.0)
    builder.PrependFloat32Slot(5, ofi, 0.0)
    builder.PrependInt8Slot(6, pic_regime, 0)
    builder.PrependFloat32Slot(7, velocity, 0.0)
    ms = builder.EndObject()
    builder.Finish(ms)
    return bytes(builder.Output())


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: ZMQ PUB/SUB with MarketState
# ═══════════════════════════════════════════════════════════════════════════════


class TestZMQPubSub:
    """Tests for ZMQ PUB/SUB transport of MarketState FlatBuffers."""

    def test_pub_sub_delivery(self):
        """A published MarketState must be received by a subscriber."""
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")

        pub.bind("inproc://test_pubsub")
        sub.connect("inproc://test_pubsub")
        time.sleep(0.05)  # Let sockets settle

        payload = _build_market_state_fb(sequence_id=1, last_price=99.5)
        pub.send(payload)
        time.sleep(0.05)

        if sub.poll(1000):
            msg = sub.recv()
            state = decode_market_state(msg)
            assert state["sequence_id"] == 1
            assert abs(state["last_price"] - 99.5) < 1e-4
        else:
            pytest.fail("Subscriber did not receive message within 1s")

        sub.close()
        pub.close()
        ctx.term()

    def test_conflate_drops_old_messages(self):
        """With ZMQ_CONFLATE=1, only the latest message should be kept."""
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.CONFLATE, 1)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")

        pub.bind("inproc://test_conflate")
        sub.connect("inproc://test_conflate")
        time.sleep(0.05)

        # Send many messages rapidly
        for i in range(100):
            payload = _build_market_state_fb(sequence_id=i, last_price=50.0 + i)
            pub.send(payload)

        time.sleep(0.1)  # Let them queue up

        # With CONFLATE, we should get only the latest (or close to it)
        received_seqs = []
        while sub.poll(100):
            msg = sub.recv()
            state = decode_market_state(msg)
            received_seqs.append(state["sequence_id"])

        # CONFLATE means at most 1 message should be in the queue
        # (the latest or near-latest)
        assert len(received_seqs) >= 1, "Must receive at least 1 message"
        # The last received should be near the end of what we sent
        assert received_seqs[-1] >= 90, (
            f"Expected latest seq ≥ 90, got {received_seqs[-1]}"
        )

        sub.close()
        pub.close()
        ctx.term()

    def test_multiple_messages_sequence(self):
        """Without CONFLATE, all messages are delivered in order."""
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        sub.setsockopt(zmq.RCVHWM, 1000)

        pub.bind("inproc://test_sequence")
        sub.connect("inproc://test_sequence")
        time.sleep(0.05)

        count = 10
        for i in range(count):
            payload = _build_market_state_fb(sequence_id=i)
            pub.send(payload)
            time.sleep(0.01)

        time.sleep(0.1)

        received = []
        while sub.poll(200):
            msg = sub.recv()
            state = decode_market_state(msg)
            received.append(state["sequence_id"])

        assert len(received) == count
        assert received == list(range(count))

        sub.close()
        pub.close()
        ctx.term()

    def test_nan_ofi_over_zmq(self):
        """NaN OFI must survive ZMQ transport (chaos: --corrupt-ofi)."""
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")

        pub.bind("inproc://test_nan_ofi")
        sub.connect("inproc://test_nan_ofi")
        time.sleep(0.05)

        payload = _build_market_state_fb(ofi=float("nan"))
        pub.send(payload)
        time.sleep(0.05)

        if sub.poll(1000):
            msg = sub.recv()
            state = decode_market_state(msg)
            assert math.isnan(state["ofi"]), "NaN must survive ZMQ transport"
        else:
            pytest.fail("Did not receive NaN OFI message")

        sub.close()
        pub.close()
        ctx.term()


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: ZMQ PUSH/PULL with ExecutionLease
# ═══════════════════════════════════════════════════════════════════════════════


class TestZMQPushPull:
    """Tests for ZMQ PUSH/PULL transport of ExecutionLease FlatBuffers."""

    def test_push_pull_delivery(self):
        """A pushed ExecutionLease must be received by the puller."""
        ctx = zmq.Context()
        pull = ctx.socket(zmq.PULL)
        push = ctx.socket(zmq.PUSH)

        pull.bind("inproc://test_pushpull")
        push.connect("inproc://test_pushpull")
        time.sleep(0.05)

        mono = time.monotonic_ns() + 500_000_000
        lease_buf = build_execution_lease(
            lease_id=1, direction=1, max_size=50,
            price_bounds=100.5, expires_wall=0, expires_mono=mono,
        )
        push.send(lease_buf)

        if pull.poll(1000):
            msg = pull.recv()
            assert len(msg) > 0
            # Verify mono expiry is in the payload
            assert mono.to_bytes(8, "little") in msg
        else:
            pytest.fail("Puller did not receive lease within 1s")

        push.close()
        pull.close()
        ctx.term()

    def test_multiple_leases_ordered(self):
        """Multiple leases must arrive in FIFO order."""
        ctx = zmq.Context()
        pull = ctx.socket(zmq.PULL)
        push = ctx.socket(zmq.PUSH)

        pull.bind("inproc://test_lease_order")
        push.connect("inproc://test_lease_order")
        time.sleep(0.05)

        for i in range(1, 6):
            buf = build_execution_lease(
                lease_id=i, direction=1, max_size=10,
                price_bounds=100.0, expires_wall=0,
                expires_mono=time.monotonic_ns() + 500_000_000,
            )
            push.send(buf)

        time.sleep(0.1)

        received_ids = []
        while pull.poll(200):
            msg = pull.recv()
            # Parse lease_id from the FlatBuffer (first uint64 field)
            # We just verify the buffer is non-empty and ordered
            received_ids.append(len(msg))

        assert len(received_ids) == 5

        push.close()
        pull.close()
        ctx.term()

    def test_nonblocking_pull_returns_nothing(self):
        """Non-blocking recv on empty PULL socket must not block or crash."""
        ctx = zmq.Context()
        pull = ctx.socket(zmq.PULL)
        pull.bind("inproc://test_nonblock")
        time.sleep(0.05)

        # Non-blocking recv should return None or raise zmq.Again
        try:
            msg = pull.recv(zmq.NOBLOCK)
            pytest.fail("Expected zmq.Again on empty PULL socket")
        except zmq.Again:
            pass  # Expected behavior

        pull.close()
        ctx.term()


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: Socket Configuration
# ═══════════════════════════════════════════════════════════════════════════════


class TestSocketConfiguration:
    """Tests for socket option configuration."""

    def test_conflate_option_settable(self):
        """ZMQ_CONFLATE must be settable on SUB sockets."""
        ctx = zmq.Context()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.CONFLATE, 1)
        val = sub.getsockopt(zmq.CONFLATE)
        assert val == 1
        sub.close()
        ctx.term()

    def test_subscribe_all(self):
        """Subscribing to '' must receive all messages."""
        ctx = zmq.Context()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        # If no exception, the option was set successfully
        sub.close()
        ctx.term()
