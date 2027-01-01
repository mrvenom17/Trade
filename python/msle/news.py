"""High-impact news blackout (no new trades from N minutes before to N minutes after a red-folder release).
Loaded from config/news_blackout.json, written by msle.news_sync (ForexFactory weekly feed + the manual
overrides in config/news_blackout_manual.json) or by hand:

  valid_through     last UTC moment the event list is complete for (ISO, ...Z). Older files: valid_until, a date
                    (complete through its 23:59:59 UTC). After it every entry is refused ("calendar expired"),
                    so a calendar nobody updated fails closed, not open.
  minutes_before / minutes_after   the blackout around each event.
  flatten           also close positions before an event, `flatten_lead_min` ahead of the window.
  events            [{"utc": "2027-01-08T13:30:00Z", "name": "US NFP", "symbols": ["*"]}, ...]; symbols: the
                    symbols the event blocks ("*" = every symbol, the default); matched on the part before a
                    broker suffix, case-insensitive (EURUSD blocks EURUSD.pro).
  warnings          red-folder entries without a usable time (Tentative / All Day): shown, not blocked.
"""
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from .config import CONFIG_DIR

ALL = "*"


def base(symbol: str) -> str:
    return symbol.upper().split(".")[0]


@dataclass(frozen=True)
class NewsCalendar:
    events: tuple                      # (utc datetime, name) or (utc datetime, name, symbols tuple)
    valid_until: date
    before: timedelta = timedelta(minutes=5)
    after: timedelta = timedelta(minutes=5)
    flatten: bool = False
    flatten_lead: timedelta = timedelta(minutes=2)
    warnings: tuple = ()
    valid_through: datetime | None = None

    @property
    def through(self) -> datetime:
        return self.valid_through or datetime.combine(self.valid_until, time(23, 59, 59), UTC)

    def _hits(self, e, symbol) -> bool:
        syms = e[2] if len(e) > 2 else (ALL,)
        return symbol is None or ALL in syms or base(symbol) in {base(s) for s in syms}

    def blocked(self, now: datetime, symbol: str | None = None) -> str | None:
        """Why a new entry (on `symbol`; None = any symbol) is refused now, or None."""
        if now > self.through:
            return (f"news calendar expired (valid through {self.through:%Y-%m-%d %H:%M} UTC); "
                    "sync or update config/news_blackout.json")
        for e in self.events:
            t, name = e[0], e[1]
            if t - self.before <= now < t + self.after and self._hits(e, symbol):
                return f"news blackout: {name} at {t:%Y-%m-%d %H:%M} UTC"
        return None

    def flatten_due(self, now: datetime) -> bool:
        return self.flatten and any(e[0] - self.before - self.flatten_lead <= now < e[0] + self.after for e in self.events)

    def next_event(self, now: datetime, symbol: str | None = None) -> tuple | None:
        return next(((e[0], e[1]) for e in self.events if e[0] + self.after > now and self._hits(e, symbol)), None)


def load_news(path: Path = CONFIG_DIR / "news_blackout.json") -> NewsCalendar:
    d = json.loads(Path(path).read_text())
    events = []
    for e in d["events"]:
        t = datetime.fromisoformat(e["utc"].replace("Z", "+00:00"))
        if t.tzinfo is None or t.utcoffset() != timedelta(0):
            raise ValueError(f"news event {e} must be a UTC time ending in Z")
        events.append((t, e.get("name", "high-impact news"), tuple(e.get("symbols") or (ALL,))))
    vt = d.get("valid_through")
    through = datetime.fromisoformat(vt.replace("Z", "+00:00")) if vt else None
    if through is not None and (through.tzinfo is None or through.utcoffset() != timedelta(0)):
        raise ValueError("valid_through must be a UTC time ending in Z")
    until = date.fromisoformat(d["valid_until"]) if d.get("valid_until") else through.date() if through else None
    if until is None:
        raise ValueError("news file needs valid_through or valid_until")
    return NewsCalendar(tuple(sorted(events, key=lambda e: e[0])), until,
                        timedelta(minutes=d.get("minutes_before", 5)), timedelta(minutes=d.get("minutes_after", 5)),
                        bool(d.get("flatten", False)), timedelta(minutes=d.get("flatten_lead_min", 2)),
                        tuple(w["text"] if isinstance(w, dict) else str(w) for w in d.get("warnings", ())), through)
