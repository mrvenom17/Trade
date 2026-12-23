"""Trading calendar shared by live and research: session windows, 5 PM New York rollover,
trading-day reset and the hard-flatten rule. All functions take an aware `now`."""
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from .config import Session


def at_time(now: datetime, tz: ZoneInfo, t: time) -> datetime:
    """The instant `t` falls on, on now's calendar date in `tz`."""
    return datetime.combine(now.astimezone(tz).date(), t, tz)


def day_start(now: datetime, tz: ZoneInfo, t: time) -> datetime:
    """Instant of the most recent trading-day reset at or before now."""
    r = at_time(now, tz, t)
    return r if r <= now else datetime.combine(r.date() - timedelta(days=1), t, tz)


def in_session(now: datetime, s: Session) -> bool:
    local = now.astimezone(s.tz)
    return local.weekday() in s.weekdays and any(a <= local.time() < b for a, b in s.windows)


def in_rollover(now: datetime, s: Session) -> bool:
    r = at_time(now, s.rollover_tz, s.rollover_time)
    before, after = timedelta(minutes=s.rollover_before_min), timedelta(minutes=s.rollover_after_min)
    return any(c - before <= now < c + after for c in (r - timedelta(days=1), r, r + timedelta(days=1)))


def flat_required(now: datetime, s: Session) -> bool:
    """True outside [first session open, hard flatten] on a trading weekday. Covers EOD, weekends,
    and a restart after the cutoff with a position still open."""
    local = now.astimezone(s.tz)
    if local.weekday() not in s.weekdays:
        return True
    return not (at_time(now, s.tz, s.windows[0][0]) <= now < at_time(now, s.flatten_tz, s.flatten_time))
