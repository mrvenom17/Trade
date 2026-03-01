"""
═══════════════════════════════════════════════════════════════════════════════
Day 3 Tests: Shadow Book
═══════════════════════════════════════════════════════════════════════════════
Tests ShadowBook state machine: FLAT→IN_FLIGHT→LONG/SHORT→FLAT,
duplicate blocking, and thread safety guarantees.

We test the Python model of the ShadowBook (equivalent to the C++ logic).
"""
import pytest
import threading


# ── Python ShadowBook model (mirrors C++ ShadowBook class) ───────────────────

class ShadowState:
    FLAT = 0
    IN_FLIGHT = 1
    LONG_OPEN = 2
    SHORT_OPEN = 3


class ShadowBook:
    """Python reference implementation of the C++ ShadowBook."""

    def __init__(self):
        self._state = ShadowState.FLAT
        self._order_id = ""
        self._direction = 0
        self._entry_price = 0.0
        self._fill_qty = 0.0
        self._lock = threading.Lock()

    def has_inflight_order(self) -> bool:
        with self._lock:
            return self._state == ShadowState.IN_FLIGHT

    def has_open_position(self) -> bool:
        with self._lock:
            return self._state in (ShadowState.LONG_OPEN, ShadowState.SHORT_OPEN)

    def is_blocked(self) -> bool:
        with self._lock:
            return self._state != ShadowState.FLAT

    def get_state(self) -> int:
        with self._lock:
            return self._state

    def register_inflight(self, order_id: str, direction: int):
        with self._lock:
            self._order_id = order_id
            self._direction = direction
            self._state = ShadowState.IN_FLIGHT

    def mark_filled(self, price: float, qty: float):
        with self._lock:
            self._entry_price = price
            self._fill_qty = qty
            self._state = ShadowState.LONG_OPEN if self._direction == 1 else ShadowState.SHORT_OPEN

    def mark_rejected(self):
        with self._lock:
            self._state = ShadowState.FLAT
            self._order_id = ""
            self._entry_price = 0.0
            self._fill_qty = 0.0

    def mark_flat(self):
        with self._lock:
            self._state = ShadowState.FLAT
            self._order_id = ""
            self._entry_price = 0.0
            self._fill_qty = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class TestShadowBookInit:
    def test_initial_state_is_flat(self):
        sb = ShadowBook()
        assert sb.get_state() == ShadowState.FLAT

    def test_not_blocked_initially(self):
        sb = ShadowBook()
        assert sb.is_blocked() is False

    def test_no_inflight_initially(self):
        sb = ShadowBook()
        assert sb.has_inflight_order() is False

    def test_no_position_initially(self):
        sb = ShadowBook()
        assert sb.has_open_position() is False


class TestShadowBookTransitions:
    def test_flat_to_inflight(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 1)
        assert sb.get_state() == ShadowState.IN_FLIGHT
        assert sb.has_inflight_order() is True
        assert sb.is_blocked() is True

    def test_inflight_to_long(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 1)
        sb.mark_filled(65000.0, 0.001)
        assert sb.get_state() == ShadowState.LONG_OPEN
        assert sb.has_open_position() is True
        assert sb.has_inflight_order() is False

    def test_inflight_to_short(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 2)
        sb.mark_filled(65000.0, 0.001)
        assert sb.get_state() == ShadowState.SHORT_OPEN
        assert sb.has_open_position() is True

    def test_inflight_to_rejected(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 1)
        sb.mark_rejected()
        assert sb.get_state() == ShadowState.FLAT
        assert sb.is_blocked() is False

    def test_long_to_flat(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 1)
        sb.mark_filled(65000.0, 0.001)
        sb.mark_flat()
        assert sb.get_state() == ShadowState.FLAT

    def test_short_to_flat(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 2)
        sb.mark_filled(65000.0, 0.001)
        sb.mark_flat()
        assert sb.get_state() == ShadowState.FLAT

    def test_full_lifecycle(self):
        sb = ShadowBook()
        assert sb.get_state() == ShadowState.FLAT

        sb.register_inflight("ORD_1", 1)
        assert sb.get_state() == ShadowState.IN_FLIGHT

        sb.mark_filled(65000.0, 0.001)
        assert sb.get_state() == ShadowState.LONG_OPEN

        sb.mark_flat()
        assert sb.get_state() == ShadowState.FLAT


class TestDuplicateBlocking:
    def test_blocked_when_inflight(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 1)
        # Second lease should be blocked
        assert sb.is_blocked() is True

    def test_blocked_when_long(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 1)
        sb.mark_filled(65000.0, 0.001)
        assert sb.is_blocked() is True

    def test_blocked_when_short(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 2)
        sb.mark_filled(65000.0, 0.001)
        assert sb.is_blocked() is True

    def test_not_blocked_after_flat(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 1)
        sb.mark_filled(65000.0, 0.001)
        sb.mark_flat()
        assert sb.is_blocked() is False

    def test_not_blocked_after_rejection(self):
        sb = ShadowBook()
        sb.register_inflight("ORD_1", 1)
        sb.mark_rejected()
        assert sb.is_blocked() is False


class TestShadowBookThreadSafety:
    def test_concurrent_access(self):
        """Verify no data races with concurrent reads and writes."""
        sb = ShadowBook()
        errors = []

        def writer():
            try:
                for i in range(100):
                    sb.register_inflight(f"ORD_{i}", 1)
                    sb.mark_filled(65000.0 + i, 0.001)
                    sb.mark_flat()
            except Exception as e:
                errors.append(e)

        def reader():
            try:
                for _ in range(100):
                    sb.get_state()
                    sb.is_blocked()
                    sb.has_inflight_order()
                    sb.has_open_position()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer) for _ in range(3)]
        threads += [threading.Thread(target=reader) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread errors: {errors}"

    def test_state_always_valid(self):
        """State must always be one of the 4 valid states."""
        sb = ShadowBook()
        valid_states = {ShadowState.FLAT, ShadowState.IN_FLIGHT,
                        ShadowState.LONG_OPEN, ShadowState.SHORT_OPEN}

        for i in range(50):
            assert sb.get_state() in valid_states
            sb.register_inflight(f"ORD_{i}", 1 if i % 2 == 0 else 2)
            assert sb.get_state() in valid_states
            sb.mark_filled(65000.0, 0.001)
            assert sb.get_state() in valid_states
            sb.mark_flat()
            assert sb.get_state() in valid_states
