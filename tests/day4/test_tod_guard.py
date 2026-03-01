"""
═══════════════════════════════════════════════════════════════════════════════
Day 4 Tests: Time-of-Day Guard
═══════════════════════════════════════════════════════════════════════════════
"""
import pytest
from datetime import datetime, timezone
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
from engine import TimeOfDayGuard, TOD_ACTIVE, TOD_CAUTION, TOD_DEAD_ZONE


def utc(year=2026, month=3, day=1, hour=12, minute=0, weekday_override=None):
    """Create a UTC datetime. weekday_override ignores year/month/day."""
    dt = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    return dt


class TestBTCWeekday:
    def test_monday_active(self):
        guard = TimeOfDayGuard("crypto")
        # 2026-03-02 is Monday
        tod, mult, name = guard.check(utc(2026, 3, 2, 14))
        assert tod == TOD_ACTIVE
        assert mult == 1.0
        assert name == "BTC_ACTIVE"

    def test_wednesday_active(self):
        guard = TimeOfDayGuard("crypto")
        tod, mult, name = guard.check(utc(2026, 3, 4, 10))
        assert tod == TOD_ACTIVE
        assert mult == 1.0

    def test_friday_active(self):
        guard = TimeOfDayGuard("crypto")
        tod, mult, name = guard.check(utc(2026, 3, 6, 15))
        assert tod == TOD_ACTIVE


class TestBTCWeekend:
    def test_saturday_caution(self):
        guard = TimeOfDayGuard("crypto")
        # 2026-03-07 is Saturday
        tod, mult, name = guard.check(utc(2026, 3, 7, 14))
        assert tod == TOD_CAUTION
        assert mult == 0.5
        assert name == "BTC_WEEKEND"

    def test_sunday_caution(self):
        guard = TimeOfDayGuard("crypto")
        # 2026-03-08 is Sunday
        tod, mult, name = guard.check(utc(2026, 3, 8, 10))
        assert tod == TOD_CAUTION
        assert mult == 0.5

    def test_weekend_size_halved(self):
        guard = TimeOfDayGuard("crypto")
        tod, mult, name = guard.check(utc(2026, 3, 7, 12))
        max_size = int(8 * mult)
        assert max_size == 4


class TestBTCDeadZone:
    def test_dead_zone_at_2100(self):
        guard = TimeOfDayGuard("crypto")
        tod, mult, name = guard.check(utc(2026, 3, 2, 21))
        assert tod == TOD_DEAD_ZONE
        assert mult == 0.0
        assert name == "BTC_DEAD_ZONE"

    def test_dead_zone_at_2200(self):
        guard = TimeOfDayGuard("crypto")
        tod, mult, name = guard.check(utc(2026, 3, 2, 22))
        assert tod == TOD_DEAD_ZONE

    def test_not_dead_at_2300(self):
        """23:00 is NOT in dead zone (21-23 exclusive)."""
        guard = TimeOfDayGuard("crypto")
        tod, mult, name = guard.check(utc(2026, 3, 2, 23))
        assert tod != TOD_DEAD_ZONE

    def test_not_dead_at_2059(self):
        guard = TimeOfDayGuard("crypto")
        tod, mult, name = guard.check(utc(2026, 3, 2, 20, 59))
        assert tod == TOD_ACTIVE

    def test_dead_zone_overrides_weekend(self):
        """Dead zone on weekend → still DEAD_ZONE (checked first)."""
        guard = TimeOfDayGuard("crypto")
        tod, mult, name = guard.check(utc(2026, 3, 7, 21))  # Saturday 21:00
        assert tod == TOD_DEAD_ZONE
        assert mult == 0.0


class TestFXSessions:
    def test_asian_chop(self):
        guard = TimeOfDayGuard("fx")
        tod, mult, name = guard.check(utc(2026, 3, 2, 3))
        assert tod == TOD_DEAD_ZONE
        assert name == "ASIAN_CHOP"

    def test_london_open(self):
        guard = TimeOfDayGuard("fx")
        tod, mult, name = guard.check(utc(2026, 3, 2, 9))
        assert tod == TOD_ACTIVE
        assert name == "LONDON_OPEN"

    def test_ny_overlap(self):
        guard = TimeOfDayGuard("fx")
        tod, mult, name = guard.check(utc(2026, 3, 2, 14))
        assert tod == TOD_ACTIVE
        assert name == "NY_OVERLAP"

    def test_ny_decay(self):
        guard = TimeOfDayGuard("fx")
        tod, mult, name = guard.check(utc(2026, 3, 2, 18))
        assert tod == TOD_CAUTION
        assert mult == 0.5
        assert name == "NY_DECAY"

    def test_eod_lock(self):
        guard = TimeOfDayGuard("fx")
        tod, mult, name = guard.check(utc(2026, 3, 2, 22))
        assert tod == TOD_DEAD_ZONE
        assert name == "EOD_LOCK"


class TestToDEnumValues:
    def test_active_is_zero(self):
        assert TOD_ACTIVE == 0

    def test_caution_is_one(self):
        assert TOD_CAUTION == 1

    def test_dead_zone_is_two(self):
        assert TOD_DEAD_ZONE == 2


class TestDefaultAssetClass:
    def test_default_is_crypto(self):
        guard = TimeOfDayGuard()
        assert guard.asset_class == "crypto"

    def test_unknown_asset_class_returns_active(self):
        guard = TimeOfDayGuard("equities")
        tod, mult, name = guard.check(utc(2026, 3, 2, 12))
        assert tod == TOD_ACTIVE
        assert mult == 1.0
