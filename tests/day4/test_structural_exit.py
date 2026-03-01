"""
═══════════════════════════════════════════════════════════════════════════════
Day 4 Tests: Structural Exit Logic
═══════════════════════════════════════════════════════════════════════════════
Tests the VPOC trailing stop and 3-sigma OFI bailout logic.
"""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
from engine import StructuralStopCalculator


class TestTrailingStopInit:
    def test_no_stop_initially(self):
        calc = StructuralStopCalculator()
        assert calc.active_stop == 0.0
        assert calc.direction == 0

    def test_no_hit_without_position(self):
        calc = StructuralStopCalculator()
        assert calc.check_hit(65000.0) is False


class TestTrailingStopLong:
    def test_long_stop_below_vpoc(self):
        calc = StructuralStopCalculator()
        stop = calc.update(65000.0, 1)  # LONG
        assert stop == 65000.0 - calc.VPOC_OFFSET_TICKS

    def test_long_stop_ratchets_up(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 1)
        stop = calc.update(65100.0, 1)  # VPOC rose
        assert stop == 65100.0 - calc.VPOC_OFFSET_TICKS

    def test_long_stop_never_loosens(self):
        calc = StructuralStopCalculator()
        calc.update(65100.0, 1)
        stop = calc.update(65000.0, 1)  # VPOC dropped
        assert stop == 65100.0 - calc.VPOC_OFFSET_TICKS  # Stays at higher level

    def test_long_stop_hit_below(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 1)
        stop = 65000.0 - calc.VPOC_OFFSET_TICKS
        assert calc.check_hit(stop) is True

    def test_long_stop_not_hit_above(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 1)
        assert calc.check_hit(65000.0) is False


class TestTrailingStopShort:
    def test_short_stop_above_vpoc(self):
        calc = StructuralStopCalculator()
        stop = calc.update(65000.0, 2)  # SHORT
        assert stop == 65000.0 + calc.VPOC_OFFSET_TICKS

    def test_short_stop_ratchets_down(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 2)
        stop = calc.update(64900.0, 2)  # VPOC dropped
        assert stop == 64900.0 + calc.VPOC_OFFSET_TICKS

    def test_short_stop_never_loosens(self):
        calc = StructuralStopCalculator()
        calc.update(64900.0, 2)
        stop = calc.update(65000.0, 2)  # VPOC rose
        assert stop == 64900.0 + calc.VPOC_OFFSET_TICKS  # Stays at lower level

    def test_short_stop_hit_above(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 2)
        stop = 65000.0 + calc.VPOC_OFFSET_TICKS
        assert calc.check_hit(stop) is True

    def test_short_stop_not_hit_below(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 2)
        assert calc.check_hit(65000.0) is False


class TestTrailingStopReset:
    def test_reset_clears_stop(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 1)
        calc.reset()
        assert calc.active_stop == 0.0
        assert calc.direction == 0

    def test_no_hit_after_reset(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 1)
        calc.reset()
        assert calc.check_hit(0.0) is False


class TestTrailingStopDirectionSwitch:
    def test_long_to_short_resets(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 1)  # LONG
        stop = calc.update(65000.0, 2)  # Switch to SHORT
        assert stop == 65000.0 + calc.VPOC_OFFSET_TICKS

    def test_short_to_long_resets(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 2)
        stop = calc.update(65000.0, 1)
        assert stop == 65000.0 - calc.VPOC_OFFSET_TICKS


class TestTrailingStopEdgeCases:
    def test_zero_vpoc(self):
        calc = StructuralStopCalculator()
        stop = calc.update(0.0, 1)
        assert stop == 0.0

    def test_zero_direction(self):
        calc = StructuralStopCalculator()
        stop = calc.update(65000.0, 0)
        assert stop == 0.0

    def test_offset_constant(self):
        assert StructuralStopCalculator.VPOC_OFFSET_TICKS == 5.0

    def test_consecutive_same_vpoc(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 1)
        stop = calc.update(65000.0, 1)
        assert stop == 65000.0 - calc.VPOC_OFFSET_TICKS

    def test_large_vpoc_movement(self):
        calc = StructuralStopCalculator()
        calc.update(65000.0, 1)
        stop = calc.update(66000.0, 1)  # $1000 jump
        assert stop == 66000.0 - calc.VPOC_OFFSET_TICKS
