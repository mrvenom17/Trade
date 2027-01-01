"""Week-1 live dry run (2027-01-04..08) through copilot.snapshot with the real config files: the Book 1 profile,
the Alpha .pro symbols, the week's news blackout, and synthetic MT5-like bars / quotes (no MT5, nothing sent)."""
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from msle import copilot as cp
from msle import news_sync as ns
from msle.config import CONFIG_DIR
from msle.news import NewsCalendar, load_news


def week1_calendar():
    """Sunday's sync result as the pipeline builds it: the manual week-1 events, valid through Fri Jan 8 23:59 UTC
    (independent of whatever the last live sync wrote to config/news_blackout.json)."""
    parsed = {"events": [], "warnings": [], "valid_through": "2027-01-08T23:59:00Z", "week": "2027-01-03 .. 2027-01-09"}
    doc = ns.build(parsed, json.loads((CONFIG_DIR / "news_blackout_manual.json").read_text()), ns.DEFAULTS,
                   datetime(2027, 1, 3, 7, tzinfo=UTC))
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "n.json").write_text(json.dumps(doc))
        return load_news(Path(d) / "n.json")


PROFILE, STRATS, NEWS = cp.load_profile(), cp.load_strategies(), week1_calendar()


class Feed:
    """Bars from 30 days before `now`: a flat price with a 100-point daily swing; `move` adds a ramp."""

    def __init__(self, now, spread, px=157.0, amp=0.5, move=None):
        self.t, self.spread = int(now.timestamp()), spread
        ts = np.arange(self.t - 30 * 86400, self.t + 1, 60) // 60 * 60
        ts = ts[np.array([datetime.fromtimestamp(x, UTC).weekday() < 5 for x in ts])]
        c = px + amp * np.sin(2 * np.pi * (ts % 86400) / 86400)
        if move:
            t0, t1, d = move
            c = c + d * np.clip((ts - t0) / (t1 - t0), 0, 1) * (ts >= t0)
        self.b = {"ts": ts, "volume": np.ones(len(ts)),
                  **{f"bid_{x}": c for x in "oc"}, "bid_h": c + amp / 50, "bid_l": c - amp / 50,
                  **{f"ask_{x}": c + spread for x in "oc"}, "ask_h": c + amp / 50 + spread, "ask_l": c - amp / 50 + spread}

    def now(self):
        return self.t

    def bars(self, symbol, days=30):
        return self.b

    def quote(self, symbol):
        return {"bid": float(self.b["bid_c"][-1]), "ask": float(self.b["bid_c"][-1] + self.spread)}

    def account(self):
        return None


def only(snap, strat):
    t = [t for t in snap["tickets"] if t["strategy"] == strat]
    assert len(t) == 1, snap["errors"]
    return t[0]


def test_live_config_is_book1_on_alpha_pro_symbols():
    assert (PROFILE.balance, PROFILE.daily_loss_base, PROFILE.daily_profit_cap_usd, PROFILE.execution_mode) == (
        2500, "day_start", 14.5, "copilot_alert_only")
    s = STRATS.strategies
    assert {k for k, v in s.items() if v.enabled} == {"eurusd_fade_short", "nas100_open_mom", "usdjpy_lon_trend_mom",
                                                      "gotobi_postfix_short"}
    assert {v.symbol for k, v in s.items()} == {"EURUSD.pro", "NAS100.pro", "USDJPY.pro", "XAUUSD.pro"}
    assert all(v.risk_pct == 0.25 for v in s.values())


@pytest.mark.parametrize("utc, name", [("2027-01-05T15:00", "ISM Manufacturing"), ("2027-01-07T15:00", "ISM Services"), ("2027-01-08T13:30", "Non-Farm")])
def test_week1_calendar_blocks_plus_minus_5_minutes(utc, name):
    t = datetime.fromisoformat(utc).replace(tzinfo=UTC).timestamp()
    at = lambda m: NEWS.blocked(datetime.fromtimestamp(t + m * 60, UTC))   # noqa: E731
    assert name in at(-5) and name in at(0) and name in at(4.99)
    assert at(-5.01) is None and at(5) is None


def test_no_blackout_on_wednesday_jan_6_at_10_et():
    assert NEWS.blocked(datetime(2027, 1, 6, 15, 0, tzinfo=UTC)) is None             # ISM Services is Thu Jan 7


def test_calendar_fails_closed_after_the_week():
    assert "expired" in NEWS.blocked(datetime(2027, 1, 9, 0, 0, tzinfo=UTC))
    assert NEWS.blocked(datetime(2027, 1, 8, 23, 58, tzinfo=UTC)) is None


def test_tuesday_gotobi_0625_ist_ticket_end_to_end():
    now = datetime(2027, 1, 5, 0, 56, tzinfo=UTC)                    # 06:26 IST, one minute after the fix bar opens
    snap = cp.snapshot(PROFILE, STRATS, Feed(now, spread=0.012), [], NEWS)
    t = only(snap, "gotobi_postfix_short")
    assert snap["mode"] == "copilot_alert_only" and t["approved"] and t["status"] == "pending"
    assert t["symbol"] == "USDJPY.pro" and t["side"] == -1 and t["stop"] - t["entry"] == pytest.approx(0.20)
    assert t["lots"] == 0.04 and t["risk_usd"] == pytest.approx(0.04 * 20_000 / t["stop"]) and t["risk_usd"] <= 6.25
    assert {c["name"]: c["ok"] for c in t["checks"]}["daily profit cap $14.50"]
    wide = only(cp.snapshot(PROFILE, STRATS, Feed(now, spread=0.020), [], NEWS), "gotobi_postfix_short")
    assert not wide["approved"] and [c["detail"] for c in wide["checks"] if c["name"] == "spread"] == ["2.0 / 1.8 pips"]
    late = only(cp.snapshot(PROFILE, STRATS, Feed(datetime(2027, 1, 5, 1, 1, tzinfo=UTC), 0.012), [], NEWS),
                "gotobi_postfix_short")
    assert late["status"] == "expired" and not late["approved"]          # act by 01:00 UTC = 06:30 IST
    assert not [x for x in cp.snapshot(PROFILE, STRATS, Feed(datetime(2027, 1, 4, 0, 56, tzinfo=UTC), 0.012), [],
                                       NEWS)["tickets"] if x["strategy"] == "gotobi_postfix_short"]   # Mon 4th: none


def test_nas100_entry_at_ism_time_is_blocked_then_clears():
    t0 = int(datetime(2027, 1, 5, 14, 0, tzinfo=UTC).timestamp())      # 09:00 ET reference -> +60 pts by 10:00 ET
    mk = lambda m: Feed(datetime(2027, 1, 5, 15, m, tzinfo=UTC), 1.0, px=21000.0, amp=50.0,   # noqa: E731
                        move=(t0, t0 + 3600, 60.0))
    t = only(cp.snapshot(PROFILE, STRATS, mk(2), [], NEWS), "nas100_open_mom")
    bad = {c["name"]: c["detail"] for c in t["checks"] if not c["ok"]}
    assert not t["approved"] and list(bad) == ["news ±5 min"] and "ISM Manufacturing" in bad["news ±5 min"]
    t2 = only(cp.snapshot(PROFILE, STRATS, mk(6), [], NEWS), "nas100_open_mom")
    assert t2["approved"] and t2["symbol"] == "NAS100.pro" and t2["side"] == 1


def test_expired_calendar_refuses_every_entry():
    stale = NewsCalendar((), datetime(2000, 1, 1).date())
    t = only(cp.snapshot(PROFILE, STRATS, Feed(datetime(2027, 1, 5, 0, 56, tzinfo=UTC), 0.012), [], stale),
             "gotobi_postfix_short")
    assert not t["approved"] and "expired" in next(c["detail"] for c in t["checks"] if c["name"] == "news ±5 min")
