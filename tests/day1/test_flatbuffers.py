"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 1 Tests: FlatBuffers Serialization
═══════════════════════════════════════════════════════════════════════════════
Tests the FlatBuffer encode/decode round-trip for both MarketState and
ExecutionLease, including edge cases (NaN OFI, zero fields, max values).
═══════════════════════════════════════════════════════════════════════════════
"""

import math
import struct
import time
import pytest
import flatbuffers

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from engine import decode_market_state, build_execution_lease


# ─── MarketState FlatBuffer Builder (test helper) ────────────────────────────
# We build MarketState FlatBuffers from Python using the raw flatbuffers API
# to simulate what the C++ engine produces.

def _build_market_state(
    timestamp_wall: int = 0,
    sequence_id: int = 0,
    update_mask: int = 0,
    book_status: int = 0,
    last_price: float = 0.0,
    ofi: float = 0.0,
    pic_regime: int = 0,
    velocity: float = 0.0,
) -> bytes:
    """Build a MarketState FlatBuffer payload (mirrors C++ CreateMarketState)."""
    builder = flatbuffers.Builder(256)
    builder.StartObject(8)  # 8 fields in MarketState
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
# TEST: MarketState Decode
# ═══════════════════════════════════════════════════════════════════════════════


class TestMarketStateDecode:
    """Tests for decode_market_state() round-trip fidelity."""

    def test_basic_round_trip(self):
        """Verify all 8 fields survive encode → decode."""
        buf = _build_market_state(
            timestamp_wall=1700000000000000000,
            sequence_id=42,
            update_mask=0x0F,
            book_status=0,
            last_price=100.25,
            ofi=0.5,
            pic_regime=1,
            velocity=-0.05,
        )
        result = decode_market_state(buf)

        assert result["timestamp_wall"] == 1700000000000000000
        assert result["sequence_id"] == 42
        assert result["update_mask"] == 0x0F
        assert result["book_status"] == 0
        assert abs(result["last_price"] - 100.25) < 1e-4
        assert abs(result["ofi"] - 0.5) < 1e-6
        assert result["pic_regime"] == 1
        assert abs(result["velocity"] - (-0.05)) < 1e-6

    def test_all_book_statuses(self):
        """Verify each BookStatus enum value decodes correctly."""
        for status in [0, 1, 2, 3]:  # OK, SEQ_GAP, SNAPSHOT_REBUILD, STALE
            buf = _build_market_state(book_status=status)
            result = decode_market_state(buf)
            assert result["book_status"] == status, f"BookStatus {status} failed"

    def test_all_pic_regimes(self):
        """Verify each PICRegime enum value decodes correctly."""
        for regime in [0, 1, 2, 3]:  # ABSORPTION, CONTROLLED, BREAKOUT, VACUUM
            buf = _build_market_state(pic_regime=regime)
            result = decode_market_state(buf)
            assert result["pic_regime"] == regime, f"PICRegime {regime} failed"

    def test_nan_ofi(self):
        """Verify NaN OFI is correctly decoded (chaos: --corrupt-ofi)."""
        buf = _build_market_state(ofi=float("nan"))
        result = decode_market_state(buf)
        assert math.isnan(result["ofi"]), "NaN OFI must survive round-trip"

    def test_zero_fields(self):
        """Verify all-zero state decodes to defaults."""
        buf = _build_market_state()
        result = decode_market_state(buf)
        assert result["timestamp_wall"] == 0
        assert result["sequence_id"] == 0
        assert result["update_mask"] == 0
        assert result["book_status"] == 0
        assert result["last_price"] == 0.0
        assert result["ofi"] == 0.0
        assert result["pic_regime"] == 0
        assert result["velocity"] == 0.0

    def test_max_sequence_id(self):
        """Verify uint64 max sequence_id is handled."""
        max_u64 = (2**64) - 1
        buf = _build_market_state(sequence_id=max_u64)
        result = decode_market_state(buf)
        assert result["sequence_id"] == max_u64

    def test_negative_price_velocity(self):
        """Verify negative float values are preserved."""
        buf = _build_market_state(last_price=-1.0, velocity=-999.99)
        result = decode_market_state(buf)
        assert result["last_price"] < 0
        assert result["velocity"] < 0

    def test_large_timestamp(self):
        """Verify a future wall-clock timestamp doesn't overflow."""
        future_ns = 2_000_000_000_000_000_000  # Year ~2033
        buf = _build_market_state(timestamp_wall=future_ns)
        result = decode_market_state(buf)
        assert result["timestamp_wall"] == future_ns

    def test_update_mask_individual_bits(self):
        """Verify individual update_mask bits are decoded correctly."""
        for mask in [0x01, 0x02, 0x04, 0x08, 0x0F]:
            buf = _build_market_state(update_mask=mask)
            result = decode_market_state(buf)
            assert result["update_mask"] == mask


# ═══════════════════════════════════════════════════════════════════════════════
# TEST: ExecutionLease Build
# ═══════════════════════════════════════════════════════════════════════════════


class TestExecutionLeaseBuild:
    """Tests for build_execution_lease() output validity."""

    def test_basic_build(self):
        """Verify a lease can be built without errors."""
        mono = time.monotonic_ns() + 500_000_000
        wall = int(time.time() * 1e9) + 500_000_000
        buf = build_execution_lease(
            lease_id=1,
            direction=1,  # LONG
            max_size=50,
            price_bounds=100.50,
            expires_wall=wall,
            expires_mono=mono,
        )
        assert isinstance(buf, bytes)
        assert len(buf) > 0

    def test_output_is_valid_flatbuffer(self):
        """Verify the output can be read as a valid FlatBuffer root."""
        buf = build_execution_lease(
            lease_id=7,
            direction=2,  # SHORT
            max_size=100,
            price_bounds=99.0,
            expires_wall=0,
            expires_mono=123456789,
        )
        # Should be able to read the root offset without crashing
        root_offset = struct.unpack_from("<I", buf, 0)[0]
        assert root_offset > 0
        assert root_offset < len(buf)

    def test_monotonic_expiry_is_set(self):
        """Verify the monotonic expiry field is encoded in the buffer."""
        mono_target = 9999999999999
        buf = build_execution_lease(
            lease_id=1,
            direction=1,
            max_size=1,
            price_bounds=0.0,
            expires_wall=0,
            expires_mono=mono_target,
        )
        # The mono value should appear somewhere in the buffer
        assert mono_target.to_bytes(8, "little") in buf

    def test_lease_id_zero(self):
        """Verify lease_id=0 can be built (edge case)."""
        buf = build_execution_lease(
            lease_id=0,
            direction=0,
            max_size=0,
            price_bounds=0.0,
            expires_wall=0,
            expires_mono=0,
        )
        assert isinstance(buf, bytes)

    def test_large_lease_id(self):
        """Verify large lease_id values don't overflow."""
        buf = build_execution_lease(
            lease_id=2**63,
            direction=1,
            max_size=999,
            price_bounds=200.0,
            expires_wall=0,
            expires_mono=0,
        )
        assert isinstance(buf, bytes)

    def test_all_directions(self):
        """Verify all Direction enum values can be encoded."""
        for d in [0, 1, 2]:  # NONE, LONG, SHORT
            buf = build_execution_lease(
                lease_id=d + 1,
                direction=d,
                max_size=10,
                price_bounds=100.0,
                expires_wall=0,
                expires_mono=0,
            )
            assert len(buf) > 0
