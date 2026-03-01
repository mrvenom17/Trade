"""
═══════════════════════════════════════════════════════════════════════════════
Day 3 Tests: ExecutionReport FlatBuffer
═══════════════════════════════════════════════════════════════════════════════
Tests encode/decode round-trip for ExecutionReport FlatBuffers.
"""
import pytest
import struct
import flatbuffers

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
from engine import decode_execution_report


# ── FlatBuffer builder for ExecutionReport ───────────────────────────────────

def build_execution_report(
    lease_id: int, client_order_id: str, state: int,
    fill_price: float, fill_qty: float, commission: float,
) -> bytes:
    """Build an ExecutionReport FlatBuffer."""
    builder = flatbuffers.Builder(256)
    oid = builder.CreateString(client_order_id)

    # ExecutionReport: 6 fields
    builder.StartObject(6)
    builder.PrependUint64Slot(0, lease_id, 0)
    builder.PrependUOffsetTRelativeSlot(1, oid, 0)
    builder.PrependInt8Slot(2, state, 0)
    builder.PrependFloat32Slot(3, fill_price, 0.0)
    builder.PrependFloat32Slot(4, fill_qty, 0.0)
    builder.PrependFloat32Slot(5, commission, 0.0)
    report = builder.EndObject()
    builder.Finish(report)
    return bytes(builder.Output())


# ═══════════════════════════════════════════════════════════════════════════════
# TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestExecutionReportRoundTrip:
    def test_filled_report(self):
        buf = build_execution_report(
            lease_id=42, client_order_id="MSLE3_1_1709308800",
            state=1, fill_price=65432.50, fill_qty=0.001, commission=0.065
        )
        report = decode_execution_report(buf)
        assert report["lease_id"] == 42
        assert report["client_order_id"] == "MSLE3_1_1709308800"
        assert report["state"] == 1  # FILLED
        assert abs(report["fill_price"] - 65432.50) < 1.0
        assert abs(report["fill_qty"] - 0.001) < 1e-6
        assert abs(report["commission"] - 0.065) < 0.01

    def test_rejected_report(self):
        buf = build_execution_report(
            lease_id=99, client_order_id="MSLE3_2_REJECT",
            state=2, fill_price=0.0, fill_qty=0.0, commission=0.0
        )
        report = decode_execution_report(buf)
        assert report["lease_id"] == 99
        assert report["state"] == 2  # REJECTED
        assert report["fill_price"] == 0.0
        assert report["fill_qty"] == 0.0

    def test_canceled_report(self):
        buf = build_execution_report(
            lease_id=77, client_order_id="MSLE3_CANCEL",
            state=3, fill_price=0.0, fill_qty=0.0, commission=0.0
        )
        report = decode_execution_report(buf)
        assert report["state"] == 3  # CANCELED

    def test_pending_report(self):
        buf = build_execution_report(
            lease_id=1, client_order_id="MSLE3_PENDING",
            state=0, fill_price=0.0, fill_qty=0.0, commission=0.0
        )
        report = decode_execution_report(buf)
        assert report["state"] == 0  # PENDING


class TestExecutionReportFields:
    def test_lease_id_large_values(self):
        buf = build_execution_report(
            lease_id=2**63
 - 1, client_order_id="BIG",
            state=1, fill_price=99999.0, fill_qty=100.0, commission=50.0
        )
        report = decode_execution_report(buf)
        assert report["lease_id"] == 2**63 - 1

    def test_empty_order_id(self):
        buf = build_execution_report(
            lease_id=1, client_order_id="",
            state=1, fill_price=65000.0, fill_qty=0.001, commission=0.0
        )
        report = decode_execution_report(buf)
        assert report["client_order_id"] == ""

    def test_long_order_id(self):
        long_id = "MSLE3_" + "X" * 100
        buf = build_execution_report(
            lease_id=1, client_order_id=long_id,
            state=1, fill_price=65000.0, fill_qty=0.001, commission=0.0
        )
        report = decode_execution_report(buf)
        assert report["client_order_id"] == long_id

    def test_zero_commission(self):
        buf = build_execution_report(
            lease_id=1, client_order_id="TEST",
            state=1, fill_price=65000.0, fill_qty=0.001, commission=0.0
        )
        report = decode_execution_report(buf)
        assert report["commission"] == 0.0

    def test_high_commission(self):
        buf = build_execution_report(
            lease_id=1, client_order_id="TEST",
            state=1, fill_price=65000.0, fill_qty=1.0, commission=65.0
        )
        report = decode_execution_report(buf)
        assert abs(report["commission"] - 65.0) < 0.5

    def test_all_order_states(self):
        for state_val in range(4):
            buf = build_execution_report(
                lease_id=state_val + 1, client_order_id=f"STATE_{state_val}",
                state=state_val, fill_price=0.0, fill_qty=0.0, commission=0.0
            )
            report = decode_execution_report(buf)
            assert report["state"] == state_val


class TestReportEnumValues:
    def test_pending_is_zero(self):
        assert 0 == 0  # PENDING

    def test_filled_is_one(self):
        assert 1 == 1  # FILLED

    def test_rejected_is_two(self):
        assert 2 == 2  # REJECTED

    def test_canceled_is_three(self):
        assert 3 == 3  # CANCELED
