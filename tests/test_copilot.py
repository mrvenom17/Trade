"""Manual-execution co-pilot: sizing, Alpha Direct rule maths, tickets, and that nothing can place an order."""
import inspect
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from msle import copilot as cp
from msle import engine
from msle.executor import Executor
from msle.journal import Journal
from msle.mock_mt5 import MockMT5
from msle.models import OrderIntent
from test_dashboard import env  # noqa: F401  (fixture)

P = cp.AccountProfile()
T = datetime(2024, 3, 5, 12, tzinfo=UTC).timestamp()


def ev(kind, ts, **d):
    return {"kind": kind, "ts": datetime.fromtimestamp(ts, UTC).isoformat(), **d}


def test_lot_rounding_min_lot_overshoot_and_skip():
    assert cp.lots_for(6.25, 100.0)[0] == pytest.approx(0.06)              # floor, never above the target
    assert cp.lots_for(6.25, 1282.0)[0] == 0.01                            # XAU: 0.01 lot = $12.82 > target, <= $22
    lots, note = cp.lots_for(6.25, 2500.0)                                  # 0.01 lot = $25 > $22 safety cap
    assert lots == 0 and "skip" in note
    assert cp.lots_for(10_000, 10.0)[0] == 1.25                            # max lot per position
    assert cp.lots_for(6.25, 0.0)[0] == 0


def test_alpha_floors_trailing_lock_daily_reset_and_consistency():
    a = cp.account(P, [], {}, T)
    assert a["daily_floor"] == 2425 and a["trail_floor"] == 2375 and a["equity"] == 2500
    f = lambda i, pnl, t: [ev("copilot_fill", t - 60, ticket_id=f"t{i}", symbol="XAUUSD", side=1, lots=0.01, entry=1.0,
                              stop=0.5, contract_size=100), ev("copilot_close", t, ticket_id=f"t{i}", pnl=pnl)]
    days = [T - 5 * 86400, T - 4 * 86400, T - 3 * 86400]
    events = [e for i, (d, p) in enumerate(zip(days, (100.0, 60.0, 40.0))) for e in f(i, p, d)]
    a = cp.account(P, events, {}, T)
    assert a["hwm"] == 2700 and a["trail_floor"] == 2500                   # 2700 - 125 locks at the $2,500 start
    assert a["best_day"] == 100 and a["best_day_share"] == pytest.approx(0.5) and not a["payout_eligible"]
    assert a["max_safe_profit_today"] == pytest.approx(0.15 * 200 / 0.85)
    assert a["day_start"] == 2700 and a["daily_floor"] == 2625            # resets each 22:01 UTC
    reset = datetime.fromisoformat(a["reset_utc"])
    assert (reset.hour, reset.minute) == (22, 1) and 0 < a["reset_in_s"] <= 86400


def test_book1_profile_day_start_daily_limit_and_profit_cap():
    live = cp.load_profile()
    assert (live.daily_loss_base, live.daily_profit_cap_usd, live.dd_mode, live.execution_mode) == (
        "day_start", 14.5, "trailing_closed_intraday", "copilot_alert_only")
    on = {k for k, s in cp.load_strategies().strategies.items() if s.enabled}
    assert on == {"eurusd_fade_short", "nas100_open_mom", "usdjpy_lon_trend_mom", "gotobi_postfix_short"}
    p = cp.AccountProfile(daily_loss_base="day_start", daily_profit_cap_usd=14.5)
    won = [ev("copilot_fill", T - 5 * 86400 - 60, ticket_id="w", symbol="XAUUSD", side=1, lots=0.01, entry=1.0, stop=0.5,
              contract_size=100), ev("copilot_close", T - 5 * 86400, ticket_id="w", pnl=500.0)]
    assert cp.account(p, won, {}, T)["daily_floor"] == pytest.approx(3000 - 90)      # 3% of the $3,000 day start
    assert cp.account(P, won, {}, T)["daily_floor"] == pytest.approx(3000 - 75)      # "initial": 3% of $2,500
    today = [ev("copilot_fill", T - 600, ticket_id="a", symbol="XAUUSD", side=1, lots=0.01, entry=2000, stop=1987,
                contract_size=100), ev("copilot_close", T - 60, ticket_id="a", pnl=10.0),
             ev("copilot_fill", T - 30, ticket_id="b", symbol="XAUUSD", side=1, lots=0.01, entry=2000, stop=1987,
                contract_size=100)]
    q = {"XAUUSD": {"bid": 2005.0, "ask": 2005.25}}                                     # +$10 closed, +$5 floating
    a = cp.account(p, today, q, T)
    assert a["day_pnl"] == pytest.approx(15.0) and a["profit_cap_hit"]
    t = cp.ticket(sig(), cp.load_strategies().strategies["xau_ny_mom"], p, a, q["XAUUSD"], None, today, T)
    assert not t["approved"] and "daily profit cap $14.50" in {c["name"] for c in t["checks"] if not c["ok"]}
    assert not cp.account(p, today[:2], q, T)["profit_cap_hit"]                        # $10 < $14.50
    assert not cp.account(P, today, q, T)["profit_cap_hit"]                            # cap 0 = off


def sig(**k):
    return {"strategy": "xau_ny_mom", "symbol": "XAUUSD", "side": 1, "t_signal": int(T), "entry": 2000.0,
            "stop": 1987.0, "stop_dist": 13.0, "exit_utc": int(T) + 3600, "act_by_utc": int(T) + 900, "day": 1,
            "action": "enter", **k}


def test_ticket_checks_size_news_spread_and_per_asset_cap():
    p = cp.load_strategies().strategies["xau_ny_mom"]
    q = {"bid": 2000.0, "ask": 2000.25}
    a = cp.account(P, [], {}, T)
    t = cp.ticket(sig(), p, P, a, q, None, [], T)
    assert t["approved"] and t["lots"] == 0.01 and t["risk_usd"] == pytest.approx(13.0)
    bad = {c["name"] for c in cp.ticket(sig(), p, P, a, {"bid": 2000, "ask": 2001}, "news blackout: NFP", [], T)["checks"]
           if not c["ok"]}
    assert {"spread", "news ±5 min"} <= bad
    held = [ev("copilot_fill", T - 120, ticket_id="x", symbol=p.symbol, side=1, lots=0.01, entry=2000, stop=1987,
               contract_size=100)]
    t2 = cp.ticket(sig(), p, P, cp.account(P, held, {p.symbol: q}, T), q, None, held, T)
    assert not t2["approved"]                                              # $13 open + $13 new > $25 per asset
    assert {c["name"] for c in t2["checks"] if not c["ok"]} >= {"per-asset $25", "10-min same asset + side"}
    late = cp.ticket(sig(), p, P, a, q, None, [], T + 1000)
    assert not late["approved"]                                            # past its entry window


def test_profile_validation_allows_only_alert_only_mode():
    with pytest.raises(ValidationError):
        cp.AccountProfile(execution_mode="auto")
    with pytest.raises(ValidationError):
        cp.AccountProfile(per_asset_safety_usd=30)                         # above 1% of $2,500
    with pytest.raises(ValidationError):
        cp.AccountProfile(daily_reset_utc="25:00")
    doc = cp.load_strategies().model_dump()
    doc["strategies"]["xau_ny_typ_mom"] = {**doc["strategies"]["xau_ny_mom"], "enabled": True}
    with pytest.raises(ValidationError, match="no live signal"):
        cp.StrategiesFile.model_validate(doc)


def test_nothing_in_the_copilot_can_place_an_order():
    src = inspect.getsource(cp)
    assert "order_send" not in src and "order_check" not in src
    feed = cp.MT5Feed(object())
    assert not any("order" in a.lower() for a in dir(feed) if not a.startswith("__"))
    with pytest.raises(ValueError, match="sealed"):
        cp.ReplayFeed(Path("."), datetime(2025, 1, 2, tzinfo=UTC))


def test_alert_only_executor_refuses_and_engine_will_not_start_on_mt5():
    mt5 = MockMT5(balance=2500)
    j = Journal()
    ex = Executor(mt5, j, "XAUUSD", 1, alert_only=True)
    now = datetime(2024, 3, 5, 12, tzinfo=UTC)
    with pytest.raises(PermissionError):
        ex.send(OrderIntent("i1", now, 1, 1.0, 2.0, 1.0, 2000.0), 0.01, now)
    with pytest.raises(PermissionError):
        ex.flatten_all(now)
    assert mt5.sent == [] and j.events("exec_refused")
    with pytest.raises(SystemExit, match="copilot_alert_only"):
        engine.main(["--broker", "mt5", "--no-telegram"])


def test_copilot_api_replay_fill_close_and_seal(env):  # noqa: F811
    c = env["client"]
    assert c.post("/api/copilot/replay", json={"utc": "2025-02-01T10:00:00Z"}).status_code == 403
    assert c.post("/api/copilot/replay", json={"utc": "2023-03-01T15:00:00Z"}).status_code == 200
    s = c.get("/api/copilot").json()
    assert s["mode"] == "copilot_alert_only" and s["feed"] == "replay" and s["account"]["daily_floor"] == 2425
    assert c.post("/api/copilot/fill", json={"ticket_id": "nope", "lots": 0.01, "entry": 1}).status_code == 404
    j = Journal(str(env["tmp"] / "copilot_replay.sqlite"))
    t = {**sig(), "id": "xau_ny_mom:1:enter", "lots": 0.01, "contract_size": 100}
    j.log(datetime(2023, 3, 1, 14, tzinfo=UTC), "copilot_ticket", ticket_id=t["id"], ticket=t)
    assert c.post("/api/copilot/fill", json={"ticket_id": t["id"], "lots": 0.01, "entry": 2000.0}).status_code == 200
    assert c.post("/api/copilot/fill", json={"ticket_id": t["id"], "lots": 0.01, "entry": 2000.0}).status_code == 409
    r = c.post("/api/copilot/close", json={"ticket_id": t["id"], "exit": 2010.0}).json()
    assert r["pnl"] == pytest.approx(10.0)
    assert c.get("/api/copilot").json()["account"]["balance"] == pytest.approx(2510.0)
    assert not Journal(env["journal"]).events("copilot_fill")              # replay never touches the live journal
    c.post("/api/copilot/replay", json={"reset_ledger": True})
    assert c.get("/api/copilot").json()["account"]["balance"] == 2500


def test_dashboard_edits_profile_and_strategy_params_validated_and_audited(env):  # noqa: F811
    c = env["client"]
    prof = c.get("/api/config/account_profile").json()
    assert c.put("/api/config/account_profile", json={"doc": {**prof, "execution_mode": "auto"}}).status_code == 422
    assert c.put("/api/config/account_profile", json={"doc": {**prof, "balance": 5000}}).json()["changed"]
    st = c.get("/api/config/strategies").json()
    st["strategies"]["xau_ny_mom"]["risk_pct"] = 0.3
    assert c.put("/api/config/strategies", json={"doc": st, "reason": "test"}).json()["changed"]
    st["strategies"]["xau_ny_mom"]["entry_window_et"] = ["2:00", "02:15"]
    assert c.put("/api/config/strategies", json={"doc": st}).status_code == 422                 # HH:MM only
    assert cp.load_strategies(env["cfg"] / "strategies.json").strategies["xau_ny_mom"].risk_pct == 0.3
    assert {a["file"] for a in c.get("/api/config_audit").json()} >= {"account_profile.json", "strategies.json"}
