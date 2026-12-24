"""High-impact news blackout (FundingPips-style: no new trades from N minutes before to N minutes after
a high-impact USD release). Loaded from config/news_blackout.json, maintained by hand or a script:

  valid_until       last UTC date the event list is complete for. After it, every entry is refused
                    ("calendar expired"), so a calendar nobody updated fails closed, not open.
  minutes_before / minutes_after   the blackout around each event.
  flatten           also close positions before an event, `flatten_lead_min` ahead of the window,
                    so no close of ours falls inside it (server-side SL/TP can still trigger there).
  events            [{"utc": "2027-01-08T13:30:00Z", "name": "US NFP"}, ...]
"""
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from .config import CONFIG_DIR


@dataclass(frozen=True)
class NewsCalendar:
    events: tuple[tuple[datetime, str], ...]
    valid_until: date
    before: timedelta = timedelta(minutes=5)
    after: timedelta = timedelta(minutes=5)
    flatten: bool = False
    flatten_lead: timedelta = timedelta(minutes=2)

    def blocked(self, now: datetime) -> str | None:
        """Why a new entry is refused now, or None."""
        if now.astimezone(UTC).date() > self.valid_until:
            return f"news calendar expired (valid_until {self.valid_until}); update config/news_blackout.json"
        for t, name in self.events:
            if t - self.before <= now < t + self.after:
                return f"news blackout: {name} at {t:%Y-%m-%d %H:%M} UTC"
        return None

    def flatten_due(self, now: datetime) -> bool:
        return self.flatten and any(t - self.before - self.flatten_lead <= now < t + self.after for t, _ in self.events)

    def next_event(self, now: datetime) -> tuple[datetime, str] | None:
        return next(((t, n) for t, n in self.events if t + self.after > now), None)


def load_news(path: Path = CONFIG_DIR / "news_blackout.json") -> NewsCalendar:
    d = json.loads(Path(path).read_text())
    events = []
    for e in d["events"]:
        t = datetime.fromisoformat(e["utc"].replace("Z", "+00:00"))
        if t.tzinfo is None or t.utcoffset() != timedelta(0):
            raise ValueError(f"news event {e} must be a UTC time ending in Z")
        events.append((t, e.get("name", "high-impact news")))
    return NewsCalendar(tuple(sorted(events)), date.fromisoformat(d["valid_until"]),
                        timedelta(minutes=d.get("minutes_before", 5)), timedelta(minutes=d.get("minutes_after", 5)),
                        bool(d.get("flatten", False)), timedelta(minutes=d.get("flatten_lead_min", 2)))
