"""
Day 5 — __slots__ Enforcement Tests
Validates that all Day 5 optimized classes use __slots__ to prevent
dynamic __dict__ allocation and reduce memory footprint.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

import pytest


SLOTTED_CLASSES = [
    "IncrementalVolumeProfile",
    "EWMAVolatility",
    "KaufmanER",
    "RegimeMatrix",
    "VolumeVelocityTracker",
    "TimeOfDayGuard",
    "StructuralStopCalculator",
]


class TestSlots:
    """Test that all optimized classes have __slots__."""

    @pytest.mark.parametrize("cls_name", SLOTTED_CLASSES)
    def test_class_has_slots(self, cls_name):
        """Each class should have __slots__ defined."""
        import engine
        cls = getattr(engine, cls_name)
        assert hasattr(cls, '__slots__'), f"{cls_name} missing __slots__"

    @pytest.mark.parametrize("cls_name", SLOTTED_CLASSES)
    def test_no_dict(self, cls_name):
        """Instances of slotted classes should NOT have __dict__."""
        import engine
        cls = getattr(engine, cls_name)
        if cls_name == "TimeOfDayGuard":
            obj = cls(asset_class="crypto")
        else:
            obj = cls()
        assert not hasattr(obj, '__dict__'), \
            f"{cls_name} instance has __dict__ — __slots__ not effective"

    @pytest.mark.parametrize("cls_name", SLOTTED_CLASSES)
    def test_arbitrary_attr_blocked(self, cls_name):
        """Assigning an arbitrary attribute should raise AttributeError."""
        import engine
        cls = getattr(engine, cls_name)
        if cls_name == "TimeOfDayGuard":
            obj = cls(asset_class="crypto")
        else:
            obj = cls()
        with pytest.raises(AttributeError):
            obj.totally_fake_attribute = 42

    def test_volume_profile_slots_content(self):
        """IncrementalVolumeProfile slots should include bin_size, bins, vpoc_key, vpoc_volume."""
        from engine import IncrementalVolumeProfile
        expected = {'bin_size', 'bins', 'vpoc_key', 'vpoc_volume'}
        actual = set(IncrementalVolumeProfile.__slots__)
        assert expected == actual

    def test_ewma_volatility_slots_content(self):
        """EWMAVolatility slots should include variance, prev_price, prev_time_ns, initialized, prev_variance."""
        from engine import EWMAVolatility
        expected = {'variance', 'prev_price', 'prev_time_ns', 'initialized', 'prev_variance'}
        actual = set(EWMAVolatility.__slots__)
        assert expected == actual

    def test_kaufman_er_slots_content(self):
        """KaufmanER slots should include period, _buf, _idx, _count, _last_er."""
        from engine import KaufmanER
        expected = {'period', '_buf', '_idx', '_count', '_last_er'}
        actual = set(KaufmanER.__slots__)
        assert expected == actual

    def test_regime_matrix_slots_content(self):
        """RegimeMatrix slots should include prev_regime, was_trending."""
        from engine import RegimeMatrix
        expected = {'prev_regime', 'was_trending'}
        actual = set(RegimeMatrix.__slots__)
        assert expected == actual

    def test_volume_velocity_slots_content(self):
        """VolumeVelocityTracker slots should include window_size, _buf, _idx, _count."""
        from engine import VolumeVelocityTracker
        expected = {'window_size', '_buf', '_idx', '_count'}
        actual = set(VolumeVelocityTracker.__slots__)
        assert expected == actual

    def test_tod_guard_slots_content(self):
        """TimeOfDayGuard slots should include asset_class."""
        from engine import TimeOfDayGuard
        expected = {'asset_class'}
        actual = set(TimeOfDayGuard.__slots__)
        assert expected == actual

    def test_structural_stop_slots_content(self):
        """StructuralStopCalculator slots should include active_stop, direction."""
        from engine import StructuralStopCalculator
        expected = {'active_stop', 'direction'}
        actual = set(StructuralStopCalculator.__slots__)
        assert expected == actual

    def test_memory_footprint_reduced(self):
        """Slotted instance should be smaller than a dict-based instance."""
        from engine import KaufmanER
        obj = KaufmanER(period=14)
        # Slotted objects don't have __dict__, so sys.getsizeof is smaller
        import sys as _sys
        size = _sys.getsizeof(obj)
        # Typical slotted object is < 100 bytes, dict-based can be > 200
        assert size < 200, f"KaufmanER instance size {size} seems too large for __slots__"
