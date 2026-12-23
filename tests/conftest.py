from datetime import UTC, datetime, timedelta
from itertools import count

import pytest

from msle.config import load_risk, load_session
from msle.executor import Executor
from msle.journal import Journal
from msle.mock_mt5 import MockMT5
from msle.models import OrderIntent, Tick
from msle.risk_gatekeeper import RiskGatekeeper

# Wednesday 2027-01-13 is winter: London = UTC, New York = UTC-5 (reset 22:00 UTC).
WIN = datetime(2027, 1, 13, tzinfo=UTC)
# Wednesday 2027-07-14 is summer: London = UTC+1, New York = UTC-4 (reset 21:00 UTC).
SUM = datetime(2027, 7, 14, tzinfo=UTC)


def at(base: datetime, hhmm: str, s: int = 0) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return base + timedelta(hours=h, minutes=m, seconds=s)


class Rig:
    """Mock MT5 + journal + executor + gatekeeper, with helpers to drive time and price."""
    _ids = count(1)

    def __init__(self, journal_path=":memory:", mock=None, risk=None, session=None):
        self.mt5 = mock or MockMT5()
        self.risk = load_risk(**(risk or {}))
        self.session = load_session(**(session or {}))
        self.journal = Journal(str(journal_path))
        self.ex = Executor(self.mt5, self.journal, self.risk.symbol, self.risk.magic)
        self.gk = RiskGatekeeper(self.mt5, self.ex, self.journal, self.risk, self.session)

    def tick(self, now, bid, spread=0.20):
        self.mt5.set_tick(bid, round(bid + spread, 2), now)
        self.gk.on_tick(Tick(now, bid, round(bid + spread, 2)))
        return self.gk.supervise(now)

    def warm(self, now, bid=2650.0, spread=0.20, n=120):
        """n one-second ticks ending at `now`, so the spread median is ready."""
        for i in range(n, 0, -1):
            self.mt5.set_tick(bid, round(bid + spread, 2), now - timedelta(seconds=i))
            self.gk.on_tick(Tick(now - timedelta(seconds=i), bid, round(bid + spread, 2)))
        return self.tick(now, bid, spread)

    def intent(self, now, side=1, sl=2.0, tp=3.0, atr=2.0, prob=None, age_s=0.0, id=None):
        px = self.mt5.tick.ask if side > 0 else self.mt5.tick.bid
        return OrderIntent(id or f"t{next(self._ids)}", now - timedelta(seconds=age_s), side, sl, tp, atr, px, prob, "test")

    def events(self, kind):
        return self.journal.events(kind)


@pytest.fixture
def rig():
    return Rig()
