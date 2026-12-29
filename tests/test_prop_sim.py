"""prop_sim: rule overrides on presets, the minute engine's breaches (daily, max DD modes, per-asset incl. pair
legs, profit cap), evaluation phases, and the dashboard endpoints (2025-2026 seal still enforced)."""
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

import prop_sim as ps
from test_dashboard import env  # noqa: F401  (fixture)

DAY0 = int(datetime(2023, 3, 6, 12, tzinfo=UTC).timestamp())        # Monday noon UTC


def trade(day, close, worst=None, side=1, sym="XAUUSD", legs=None, minutes=None, risk_pct=0.5, risk_1lot=1000.0):
    """A book() row in $ at 1 lot: close / worst marks per minute."""
    close = np.asarray(close, float)
    worst = np.asarray(worst if worst is not None else close, float)
    ts = DAY0 + day * 86400 + (np.arange(len(close)) if minutes is None else np.asarray(minutes)) * 60
    asset = ps.ASSETS.get(sym, sym)
    return {"name": "k", "sym": sym, "pair": legs is not None, "side": side, "t_in": int(ts[0]), "t_out": int(ts[-1]) + 60,
            "ts": ts, "close": close, "worst": np.minimum(worst, close), "risk_1lot": risk_1lot, "R1": risk_1lot,
            "legs": legs if legs is not None else ((asset, side, close, np.minimum(worst, close)),),
            "risk_pct": risk_pct, "spec": None if legs is not None else ps.SYMBOLS[sym]}


def ev(rows, **over):
    R = ps.rules_of({"starting_balance": 10_000.0, "max_lot": 100.0, **over})
    return ps.evaluate(pd.DataFrame(rows).sort_values("t_in").reset_index(drop=True), R), R


def test_presets_fill_editable_rules_and_overrides_win():
    R = ps.rules_of({"daily_loss_pct": 2.0, "symbols": {"XAUUSD": {"contract_size": 10.0}}}, "Alpha Direct $2.5K")
    assert R["starting_balance"] == 2500.0 and R["max_risk_per_asset_pct"] == 1.0 and R["daily_loss_pct"] == 2.0
    assert R["symbols"]["XAUUSD"]["contract_size"] == 10.0 and R["symbols"]["XAUUSD"]["min_lot"] == 0.01
    assert ps.rules_of(preset="Personal / No Prop Limits")["max_dd_pct"] == 0.0
    for bad in ({"made_up": 1}, {"dd_mode": "weird"}, {"daily_loss_pct": 120}, {"eval_phases": 3}, {"risk_pct": 0}):
        with pytest.raises(ValueError):
            ps.rules_of(bad)
    assert all(k in ps.RULES or k == "note" for p in ps.PRESETS.values() for k in p)


def test_daily_loss_is_checked_on_the_worst_mark_and_zero_turns_it_off():
    # 0.5% of 10k = $50 target / $1,000 per lot -> 0.05 lot; worst -$3,000/lot -> -$150 intraday, closes at -$20
    rows = [trade(0, [0, -100, -400], worst=[0, -3000, -500]), trade(3, [0, 50, 100])]
    e, _ = ev(rows, daily_loss_pct=1.0)
    assert {o["end"] for o in e["starts"]} <= {"daily", "open"} and e["full"]["daily_days"] == 1
    e, _ = ev(rows, daily_loss_pct=0.0)
    assert e["full"]["daily_days"] == 0


def test_static_vs_trailing_drawdown_floors():
    up = [trade(d, [0, 2000, 4000]) for d in range(3)]                   # +$200 a day at 0.05 lot
    dip = trade(4, [0, -3000, -7000], worst=[0, -3000, -7000])           # -$350 from the high-water mark
    e, _ = ev(up + [dip], max_dd_pct=5.0, dd_mode="static")              # floor 9,500: 10,600 - 350 is fine
    assert e["full"]["dd_days"] == 0
    e, _ = ev(up + [dip], max_dd_pct=3.0, dd_mode="trailing_closed_intraday")   # floor 10,600 - 300
    assert e["full"]["dd_days"] == 1
    e, _ = ev(up + [dip], max_dd_pct=3.0, dd_mode="trailing_closed_intraday", trailing_lock_at_start=True)
    assert e["full"]["dd_days"] == 0                                     # floor locked at 10,000


def test_per_asset_cap_sees_each_pair_leg_even_when_the_pair_nets_out():
    la, lb = np.array([0, -600.0, -50]), np.array([0, 580.0, 40])        # legs: -$30 / +$29 at 0.05 notional
    pair = trade(0, la + lb, legs=(("XAU", 1, la, la), ("EUR", -1, lb, lb)))
    e, R = ev([pair, trade(5, [0, 1, 2])], max_risk_per_asset_pct=0.25, daily_loss_pct=1.0)
    assert e["full"]["hits"] == 1 and e["full"]["daily_days"] == 0 and e["full"]["amax"]["XAU"] == pytest.approx(30.0)
    o = ps.block_sim([pd.DataFrame([pair]).itertuples().__next__()], (0.05,), R)
    assert o["asset_hit"]["XAU"] == 1 and o["asset_hit"]["EUR"] is None


def test_profit_cap_closes_everything_and_blocks_later_entries_that_day():
    a = trade(0, [0, 3000, 6000, 1000])
    b = trade(0, [0, 2000], minutes=[10, 11])                              # enters after the cap fired
    R = ps.rules_of({"starting_balance": 10_000.0, "daily_profit_cap_usd": 100.0, "max_lot": 100.0})
    rows = list(pd.DataFrame([a, b]).itertuples())
    o = ps.block_sim(rows, (0.05, 0.05), R)
    assert o["fired"] == 1 and len(o["closes"]) == 1 and o["closes"][0][1] == pytest.approx(0.05 * 3000)


def test_two_phase_evaluation_then_payout_with_consistency():
    rows = [trade(d, [0, 1000, 2000]) for d in range(0, 120)]           # +$100 / day at 0.05 lot
    e, R = ev(rows, eval_phases=2, phase1_target_pct=2.0, phase2_target_pct=1.0, payout_min_profit_pct=1.0,
              consistency_best_day_pct=50.0, profit_split_pct=80.0)
    o = e["starts"][0]
    assert o["end"] == "payout" and len(o["t_phase"]) == 2
    s = ps.summarize(e, R)
    assert s["phase1_pass_%"] == s["phase2_pass_%"] == s["payout_%"] == 100.0
    assert s["expected_payout_$"] == pytest.approx(0.8 * s["payout_$_med"])


def test_max_losses_per_day_skips_the_next_entries():
    rows = [trade(0, [0, -500], minutes=[0, 1]), trade(0, [0, -500], minutes=[5, 6]), trade(0, [0, 900], minutes=[9, 10])]
    R = ps.rules_of({"max_losses_per_day": 2})
    keep = ps.discipline([(t, 0.05) for t in pd.DataFrame(rows).itertuples()], R)
    assert len(keep) == 2
    assert len(ps.discipline([(t, 0.05) for t in pd.DataFrame(rows).itertuples()], ps.rules_of({"stop_after_first_win": True}))) == 3


def test_seal_is_enforced_in_the_engine():
    with pytest.raises(ValueError, match="sealed"):
        ps.run({"x": None}, ps.rules_of(), start=int(datetime(2025, 1, 2, tzinfo=UTC).timestamp()))


# ---- dashboard endpoints ------------------------------------------------------------------------------------
def wait(c, job):
    import time                                                          # noqa: PLC0415
    for _ in range(200):
        j = c.get(f"/api/jobs/{job}").json()
        if j["status"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_prop_endpoints_presets_custom_rules_and_the_seal(env):  # noqa: F811
    c = env["client"]
    d = c.get("/api/prop/presets").json()
    assert "Alpha Direct $2.5K" in d["presets"] and "trailing_hwm_intraday" in d["dd_modes"]
    body = {"keys": ["a__xau"], "rules": {"daily_loss_pct": 2.5, "max_dd_pct": 7.0, "dd_mode": "static"}}
    assert c.post("/api/prop/sim", json={**body, "start": "2025-01-02"}).status_code == 403
    assert c.post("/api/prop/sim", json={**body, "end": "2026-03-01"}).status_code == 403
    assert c.post("/api/prop/sim", json={**body, "rules": {"made_up": 1}}).status_code == 422
    assert c.post("/api/prop/sim", json={**body, "preset": "Nope"}).status_code == 422
    assert c.post("/api/prop/sim", json={**body, "keys": ["../x"]}).status_code == 404
    j = wait(c, c.post("/api/prop/sim", json=body).json()["job"])
    assert j["status"] == "done", j
    assert j["result"]["rules"]["daily_loss_pct"] == 2.5 and j["result"]["limits"]["max_dd_$"] == pytest.approx(700.0)
    r = c.post("/api/portfolio", json={"risk": {"a__xau": 0.25}, "mc_iters": 200, "ruin_pct": 5.0}).json()
    assert wait(c, r["job"])["result"]["mc"]["ruin_pct"] == 5.0


def test_backtest_endpoints_validate_before_queueing(env):  # noqa: F811
    c = env["client"]
    reg = c.get("/api/backtest/registry").json()
    assert {p["pair"] for p in reg["pairs"]} >= {"XAUUSD/EURUSD", "EURUSD/USDJPY", "XAUUSD/XAGUSD"}
    assert "pip_size" in reg["topdown_defaults"] and "15m" in reg["timeframes"]
    assert c.post("/api/backtest", json={"strategy": "pairs", "target": "AAAAAA/BBBBBB"}).status_code == 422
    waiting = [p["pair"] for p in reg["pairs"] if p["status"] != "READY"]
    if waiting:
        assert c.post("/api/backtest", json={"strategy": "pairs", "target": waiting[0]}).status_code == 409
    assert c.post("/api/backtest", json={"strategy": "pairs", "target": "XAUUSD/EURUSD", "params": {"zz": 1}}).status_code == 422
    assert c.post("/api/backtest", json={"strategy": "topdown", "target": "XAUUSD", "params": {"entry_mode": "chase"}}).status_code == 422
    assert c.post("/api/backtest", json={"strategy": "topdown", "target": "../etc"}).status_code == 422


def test_never_stopped_run_sizes_dollar_limits_on_the_compounded_balance_rolling_starts_on_the_rule():
    # five +20R days at 0.5% (lots floored to 0.01) compound 10k -> $15,688; then -1,600 x 0.07 lot = -$112:
    # above 1% of 10k ($100), below 1% of the day-start balance ($157)
    rows = [trade(d, [0, 20000]) for d in range(5)] + [trade(7, [0, -1600])]
    e, R = ev(rows, daily_loss_pct=1.0)
    assert e["full"]["bal"] > 15_000 and e["full"]["daily_days"] == 0
    loss = [pd.DataFrame([rows[-1]]).itertuples().__next__()]
    lots = (round(0.005 * e["full"]["bal"] / 1000, 2),)
    assert ps.block_sim(loss, lots, R)["daily_hit"] is not None                     # firm rule: % of initial
    assert ps.block_sim(loss, lots, R, daily_ref=e["full"]["bal"])["daily_hit"] is None      # % of the day-start balance
    assert ps.rules_of({"daily_loss_base": "day_start"})["daily_loss_base"] == "day_start"
    with pytest.raises(ValueError, match="daily_loss_base"):
        ps.rules_of({"daily_loss_base": "equity"})
