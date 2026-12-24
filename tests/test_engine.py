"""Engine, Telegram, news blackout and operator CLI, end to end against MockMT5."""
import asyncio
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from conftest import WIN, Rig, at
from msle import cli
from msle.engine import BarBuilder, Engine
from msle.models import OrderIntent, State, Tick
from msle.news import NewsCalendar
from msle.risk_gatekeeper import RiskGatekeeper
from msle.telegram import Telegram


class OnceStrategy:
    """Buys on the first closed bar at or after `go`."""
    name = "once"

    def __init__(self, go):
        self.go, self.done, self.seen = go, False, []

    def on_bar(self, bars, now):
        self.seen.append(len(bars["ts"]))
        if self.done or now < self.go:
            return None
        self.done = True
        return OrderIntent(f"once-{now:%H%M}", now, 1, 2.0, 3.0, 2.0, float(bars["c"][-1]), None, self.name)


def open_news(events=(), **kw):
    return NewsCalendar(tuple(events), date(2099, 1, 1), **kw)


def make(rig: Rig, strategy=None, news=None):
    if news is not None:
        rig.gk = RiskGatekeeper(rig.mt5, rig.ex, rig.journal, rig.risk, rig.session, news)
    return Engine(rig.mt5, rig.gk, rig.journal, strategy, 5, wall=lambda: 0.0)


def drive(eng, rig, t0, t1, every_s=5, bid=2650.0, spread=0.20):
    now = t0
    while now <= t1:
        rig.mt5.set_tick(bid, round(bid + spread, 2), now)
        eng.step(now)
        now += timedelta(seconds=every_s)
    return now - timedelta(seconds=every_s)


# ---- bars ----------------------------------------------------------------------------------
def test_bar_builder_closes_on_next_bar_and_on_clock():
    b = BarBuilder(5)
    t0 = at(WIN, "09:00")
    assert b.update(Tick(t0, 100.0, 100.2)) == 0
    b.update(Tick(t0 + timedelta(minutes=2), 101.0, 101.2))
    b.update(Tick(t0 + timedelta(minutes=4), 99.0, 99.4))
    assert b.update(Tick(t0 + timedelta(minutes=5), 100.0, 100.2)) == 1     # first tick of the next bar
    a = b.arrays()
    assert a["ts"][-1] == int(t0.timestamp()) and (a["o"][-1], a["h"][-1], a["l"][-1], a["c"][-1]) == (
        pytest.approx(100.1), pytest.approx(101.1), pytest.approx(99.2), pytest.approx(99.2))
    assert a["spread"][-1] == pytest.approx((0.2 + 0.2 + 0.4) / 3) and a["volume"][-1] == 3
    assert b.roll(t0 + timedelta(minutes=9, seconds=59)) == 0 and b.roll(t0 + timedelta(minutes=10)) == 1


# ---- the loop ------------------------------------------------------------------------------
def test_engine_trades_reports_and_kills_end_to_end(tmp_path):
    rig = Rig(tmp_path / "j.sqlite")
    strat = OnceStrategy(at(WIN, "09:05"))
    eng = make(rig, strat, open_news())
    eng.start(at(WIN, "08:50"))
    drive(eng, rig, at(WIN, "08:50"), at(WIN, "09:07"))
    assert strat.seen and strat.done and eng.gk.state == State.IN_POSITION
    assert any(m.startswith("FILL BUY") for m in eng.outbox)
    status = eng.handle("/status", at(WIN, "09:07"))
    assert "state IN_POSITION" in status and "position BUY" in status and "news: clear" in status
    reply = eng.handle("/kill fat finger", at(WIN, "09:07", 30))
    assert "KILLED" in reply and eng.gk.state == State.KILLED and not rig.mt5.positions
    assert any("KILL: telegram /kill: fat finger" in m for m in eng.outbox)
    assert any(m.startswith("CLOSED ticket") for m in eng.outbox)

    # restart: still killed; the CLI resets it with the engine stopped; a new engine is no longer killed
    rig2 = Rig(tmp_path / "j.sqlite", mock=rig.mt5)
    assert make(rig2).gk.kill_reason
    assert cli.main(["--journal", str(tmp_path / "j.sqlite"), "reset-kill", "--reason", "test", "--yes"],
                    wall=lambda: 1e12) == 0
    rig3 = Rig(tmp_path / "j.sqlite", mock=rig.mt5)
    e3 = make(rig3)
    e3.start(at(WIN, "09:10"))
    assert e3.gk.kill_reason is None and e3.gk.state != State.KILLED
    assert rig3.journal.events("reset_kill")[0]["reason"] == "test"


def test_cli_refuses_while_engine_heartbeat_is_fresh(tmp_path):
    rig = Rig(tmp_path / "j.sqlite")
    rig.gk.kill("x", at(WIN, "09:00"))
    rig.journal.save_state({"engine_heartbeat": 1000.0})
    args = ["--journal", str(tmp_path / "j.sqlite"), "reset-kill", "--reason", "r", "--yes"]
    assert cli.main(args, wall=lambda: 1005.0) == 2
    assert cli.main(args + ["--force"], wall=lambda: 1005.0) == 0


def test_daily_lock_reset_comes_back_if_still_below_the_floor(tmp_path):
    rig = Rig(tmp_path / "j.sqlite")
    rig.warm(at(WIN, "09:00"))
    rig.mt5.balance -= 2_500                                  # 2.5% down on the day: daily floor breached
    rig.tick(at(WIN, "09:00", 5), 2650.0)
    assert rig.gk.state == State.LOCKED_DD
    assert cli.main(["--journal", str(tmp_path / "j.sqlite"), "reset-daily-lock", "--reason", "r", "--yes"],
                    wall=lambda: 1e12) == 0
    rig2 = Rig(tmp_path / "j.sqlite", mock=rig.mt5)
    rig2.gk.start(at(WIN, "09:01"))
    assert rig2.gk.state == State.LOCKED_DD                    # re-locked: equity is still below the floor


# ---- news blackout -------------------------------------------------------------------------
def test_news_blackout_rejects_entries_inside_the_window():
    nfp = at(WIN, "09:30")
    rig = Rig()
    gk = RiskGatekeeper(rig.mt5, rig.ex, rig.journal, rig.risk, rig.session, open_news([(nfp, "US NFP")]))
    rig.gk = gk
    for hhmm, ok in (("09:24", True), ("09:25", False), ("09:34", False), ("09:35", True)):
        now = at(WIN, hhmm)
        rig.warm(now)
        d = gk.check(rig.intent(now), now)
        assert d.approved == ok, (hhmm, d)
        if not ok:
            assert d.gate == "news" and "US NFP" in d.reason


def test_expired_calendar_fails_closed_and_flatten_runs_before_the_window():
    rig = Rig()
    stale = NewsCalendar((), date(2027, 1, 12))
    rig.gk = RiskGatekeeper(rig.mt5, rig.ex, rig.journal, rig.risk, rig.session, stale)
    now = at(WIN, "09:00")
    rig.warm(now)
    d = rig.gk.check(rig.intent(now), now)
    assert d.gate == "news" and "expired" in d.reason

    nfp = at(WIN, "09:30")
    rig = Rig()
    rig.gk = RiskGatekeeper(rig.mt5, rig.ex, rig.journal, rig.risk, rig.session,
                            open_news([(nfp, "US CPI")], flatten=True, flatten_lead=timedelta(minutes=2)))
    rig.warm(at(WIN, "09:10"))
    assert rig.gk.submit(rig.intent(at(WIN, "09:10")), at(WIN, "09:10"))[1] is not None
    assert rig.tick(at(WIN, "09:22", 59), 2650.0) == State.IN_POSITION
    rig.tick(at(WIN, "09:23"), 2650.0)                        # 09:30 - 5 min - 2 min lead
    assert not rig.mt5.positions


# ---- telegram ------------------------------------------------------------------------------
def test_telegram_only_listens_to_its_chat_and_hides_the_token(capsys):
    calls = []

    def http(url, data, timeout):
        calls.append((url, data))
        if "getUpdates" in url:
            return {"ok": True, "result": [
                {"update_id": 7, "message": {"chat": {"id": 42}, "text": "/status"}},
                {"update_id": 8, "message": {"chat": {"id": 999}, "text": "/kill"}},     # a stranger
            ]}
        raise OSError(f"boom {url}")

    tg = Telegram("SECRET123", 42, http)
    assert tg.commands(1) == ["/status"] and tg.ignored == 1 and tg.offset == 9
    assert not tg.send("hi")
    assert "SECRET123" not in capsys.readouterr().err
    assert b"offset=0" in calls[0][1] and b"timeout=1" in calls[0][1]


def test_async_run_answers_telegram_and_stops_cleanly(tmp_path):
    rig = Rig(tmp_path / "j.sqlite")
    sent, inbox = [], [["/status"]]

    class FakeTG:
        def send(self, text):
            sent.append(text)
            return True

        def commands(self, wait_s):
            import time
            time.sleep(0.01)
            return inbox.pop() if inbox else []

    eng = Engine(rig.mt5, rig.gk, rig.journal, None, 5, telegram=FakeTG())
    clock = iter(at(WIN, "09:00") + timedelta(seconds=i) for i in range(10_000))
    now = [None]

    def tick_clock():
        now[0] = next(clock)
        return now[0]

    def market(t):
        rig.mt5.set_tick(2650.0 + np.sin(t.timestamp()) * 0.1, 2650.3, t)

    async def go():
        stop = asyncio.Event()
        asyncio.get_running_loop().call_later(0.3, stop.set)
        await eng.run(stop, poll_s=0.01, clock=tick_clock, market=market)

    asyncio.run(go())
    assert sent[0].startswith("MSLE engine started") and any(s.startswith("state ") for s in sent)
    assert sent[-1].startswith("MSLE engine stopped")
    assert [e["kind"] for e in rig.journal.events()][-1] == "engine_stop"
