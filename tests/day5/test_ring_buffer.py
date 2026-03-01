"""
Day 5 — Ring Buffer Tests for PICState
Tests the C++/Python ring buffer logic: boundary, overflow, wrap-around.
We test the Python VolumeVelocityTracker as a proxy for ring buffer correctness.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

import numpy as np
import pytest


class TestNumpyRingBuffer:
    """Test the numpy-based circular buffer used by VolumeVelocityTracker."""

    def test_basic_insert_and_wrap(self):
        """Ring buffer should overwrite oldest entries after reaching capacity."""
        from engine import VolumeVelocityTracker
        vv = VolumeVelocityTracker(window_size=5)
        for i in range(1, 8):  # Insert 7 items into size-5 buffer
            vv.update(float(i))
        # After wrapping, count should be capped at 5
        assert vv._count == 5

    def test_wrap_around_values(self):
        """After wrap, buffer should contain the most recent values."""
        from engine import VolumeVelocityTracker
        vv = VolumeVelocityTracker(window_size=4)
        for v in [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]:
            vv.update(v)
        # The buffer should hold {30, 40, 50, 60} (latest 4)
        active = vv._buf[:vv._count]
        assert vv._count == 4
        assert sorted(active.tolist()) == [30.0, 40.0, 50.0, 60.0]

    def test_empty_buffer_threshold(self):
        """P5 threshold should be 0.0 if <100 samples."""
        from engine import VolumeVelocityTracker
        vv = VolumeVelocityTracker(window_size=1000)
        for i in range(50):
            vv.update(1.0)
        assert vv.get_p5_threshold() == 0.0

    def test_p5_threshold_with_data(self):
        """P5 threshold matches numpy.percentile after >100 samples."""
        from engine import VolumeVelocityTracker
        vv = VolumeVelocityTracker(window_size=500)
        rng = np.random.default_rng(42)
        vals = rng.uniform(0.1, 10.0, size=200)
        for v in vals:
            vv.update(float(v))
        expected = float(np.percentile(np.abs(vals), 5))
        actual = vv.get_p5_threshold()
        assert abs(actual - expected) < 0.1

    def test_zero_velocity_is_dead(self):
        """Zero velocity should be detected as dead if threshold > 0."""
        from engine import VolumeVelocityTracker
        vv = VolumeVelocityTracker(window_size=500)
        for _ in range(200):
            vv.update(5.0)
        assert vv.is_dead(0.0)

    def test_large_velocity_not_dead(self):
        """Large velocity should NOT be dead."""
        from engine import VolumeVelocityTracker
        vv = VolumeVelocityTracker(window_size=500)
        for _ in range(200):
            vv.update(5.0)
        assert not vv.is_dead(100.0)

    def test_ring_buffer_index_overflow(self):
        """Ring buffer should handle large index values without crashing."""
        from engine import VolumeVelocityTracker
        vv = VolumeVelocityTracker(window_size=10)
        for i in range(1000):
            vv.update(float(i % 100))
        assert vv._count == 10
        assert vv._idx == 1000

    def test_negative_velocity(self):
        """Negative velocities should be stored as absolute values."""
        from engine import VolumeVelocityTracker
        vv = VolumeVelocityTracker(window_size=100)
        result = vv.update(-5.5)
        assert result == 5.5
        assert vv._buf[0] == 5.5
