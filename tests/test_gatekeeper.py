from datetime import timedelta

import pytest

from conftest import SUM, WIN, Rig, at
from msle import broker as m
from msle.models import State
from msle.risk_gatekeeper import day_start, flat_required, in_rollover, in_session


# ---- calendar ------------------------------------------------------------------------------
@pytest.mark.parametrize("base,hhmm,expect", [
    (WIN, "07:59", False), (WIN, "08:00", True), (WIN, "10:59", True), (WIN, "11:00", False),
    (WIN, "13:00", True), (WIN, "16:29", True), (WIN, "16:30", False),
    (SUM, "07:00", True), (SUM, "15:29", True), (SUM, "15:30", False),     # London is UTC+1
])
def test_session_windows_follow_london_time(rig, base, hhmm, expect):
    assert in_session(at(base, hhmm), rig.session) is expect


def test_no_session_on_weekend(rig):
    saturday = WIN + timedelta(days=3)
    assert not in_session(at(saturday, "09:00"), rig.session)
    assert flat_required(at(saturday, "09:00"), rig.session)


@pytest.mark.parametrize("base,hhmm,expect", [
    (WIN, "21:29", False), (WIN, "21:30", True), (WIN, "22:59", True), (WIN, "23:00", False),
    (SUM, "20:29", False), (SUM, "20:30", True), (SUM, "21:59", True), (SUM, "22:00", False),
])
def test_rollover_blackout_tracks_5pm_new_york(rig, base, hhmm, expect):
    assert in_rollover(at(base, hhmm), rig.session) is expect


def test_day_reset_is_5pm_new_york_across_dst(rig):
    L = rig.risk
    assert day_start(at(WIN, "21:59"), L.day_reset_tz, L.day_reset_time) == at(WIN, "22:00") - timedelta(days=1)
    assert day_start(at(WIN, "22:00"), L.day_reset_tz, L.day_reset_time) == at(WIN, "22:00")
    assert day_start(at(SUM, "21:30"), L.day_reset_tz, L.day_reset_time) == at(SUM, "21:00")


def test_flat_required_outside_open_to_hard_flatten(rig):
    assert flat_required(at(WIN, "07:59"), rig.session)
    assert not flat_required(at(WIN, "08:00"), rig.session)
    assert not flat_required(at(WIN, "20:29"), rig.session)     # positions may run past the last window
    assert flat_required(at(WIN, "20:30"), rig.session)


# ---- gate 1: state -------------------------------------------------------------------------
def test_sleep_outside_session_rejects(rig):
    now = at(WIN, "12:00")
    assert rig.warm(now) == State.SLEEP
    d, fill = rig.gk.submit(rig.intent(now), now)
    assert (d.approved, d.gate, fill) == (False, "state", None)
    assert not rig.mt5.sent


def test_stale_and_malformed_intents_rejected(rig):
    now = at(WIN, "09:00")
    rig.warm(now)
    assert rig.gk.check(rig.intent(now, age_s=10), now).reason.startswith("stale")
    assert rig.gk.check(rig.intent(now, side=0), now).reason == "malformed intent"
    assert rig.gk.check(rig.intent(now, sl=0), now).reason == "malformed intent"


def test_kill_flattens_and_survives_restart_until_manual_reset(tmp_path):
    db = tmp_path / "j.sqlite"
    r = Rig(db)
    now = at(WIN, "09:00")
    r.warm(now)
    assert r.gk.submit(r.intent(now), now)[0].approved
    r.gk.kill("telegram /kill", now)
    assert r.gk.state == State.KILLED and not r.mt5.positions

    r2 = Rig(db, mock=r.mt5)
    r2.gk.start(now + timedelta(days=1))                      # next day: still killed
    assert r2.gk.state == State.KILLED
    r2.gk.reset_kill(now + timedelta(days=1))
    assert r2.gk.supervise(now + timedelta(days=1)) == State.ARMED


# ---- gate 3: drawdown ----------------------------------------------------------------------
def test_baseline_is_max_of_balance_and_equity_at_reset(rig):
    rig.mt5.set_tick(2650.0, 2650.2, at(WIN, "21:59"))
    rig.mt5.order_send({"action": m.TRADE_ACTION_DEAL, "symbol": "XAUUSD", "volume": 1.0,
                        "type": m.ORDER_TYPE_BUY, "comment": "manual"})
    rig.mt5.set_tick(2655.2, 2655.4, at(WIN, "22:00"))       # +5.00 x 100 oz = +500 floating
    rig.gk.supervise(at(WIN, "22:00", 30))
    reset = rig.events("day_reset")[-1]
    assert reset["baseline"] == pytest.approx(100_500) and reset["exact"]

    rig2 = Rig()
    rig2.mt5.set_tick(2650.0, 2650.2, at(WIN, "21:59"))
    rig2.mt5.order_send({"action": m.TRADE_ACTION_DEAL, "symbol": "XAUUSD", "volume": 1.0,
                         "type": m.ORDER_TYPE_BUY, "comment": "manual"})
    rig2.mt5.set_tick(2645.0, 2645.2, at(WIN, "22:00"))      # floating loss: balance wins
    rig2.gk.supervise(at(WIN, "22:00", 30))
    assert rig2.events("day_reset")[-1]["baseline"] == pytest.approx(100_000)


def test_floating_loss_breach_flattens_and_locks_until_next_day(tmp_path):
    db = tmp_path / "j.sqlite"
    r = Rig(db)
    now = at(WIN, "09:00")
    r.warm(now)                                               # baseline 100_000 -> daily floor 98_000
    r.mt5.order_send({"action": m.TRADE_ACTION_DEAL, "symbol": "XAUUSD", "volume": 2.0,
                      "type": m.ORDER_TYPE_BUY, "comment": "manual, no stop"})
    assert r.tick(now + timedelta(seconds=1), 2645.0) == State.IN_POSITION
    assert r.tick(now + timedelta(seconds=2), 2639.9) == State.LOCKED_DD   # -10.30 x 200 = -2060
    assert not r.mt5.positions and r.events("lock")
    assert r.gk.submit(r.intent(now + timedelta(seconds=3)), now + timedelta(seconds=3))[0].gate == "state"

    r2 = Rig(db, mock=r.mt5)                                  # crash + restart same day: still locked
    r2.gk.start(at(WIN, "10:00"))
    assert r2.gk.state == State.LOCKED_DD

    tomorrow = at(WIN + timedelta(days=1), "09:00")           # after 17:00 NY reset
    assert r2.warm(tomorrow) == State.ARMED
    assert r2.gk.baseline == pytest.approx(r.mt5.balance)


def test_gap_through_stop_breaches_and_locks(rig):
    now = at(WIN, "09:00")
    rig.warm(now)
    d, fill = rig.gk.submit(rig.intent(now), now)
    assert d.approved and fill
    assert rig.tick(now + timedelta(seconds=1), 2630.0) == State.LOCKED_DD   # gaps 20.00 through a 2.00 stop
    assert rig.mt5.balance < rig.gk.daily_floor


def test_overall_floor_kills(rig):
    rig.mt5.balance = 91_000                                  # below 92% of initial 100_000
    assert rig.warm(at(WIN, "09:00")) == State.KILLED
    assert "overall floor" in rig.gk.kill_reason


# ---- gate 4: tilt --------------------------------------------------------------------------
def _lose_one(rig, now):
    rig.warm(now)
    d, fill = rig.gk.submit(rig.intent(now), now)
    assert d.approved, d.reason
    return rig.tick(now + timedelta(seconds=1), fill.sl - 0.01)            # stop hit server-side


def test_three_consecutive_losses_lock_the_day(rig):
    assert _lose_one(rig, at(WIN, "09:00")) == State.ARMED
    assert _lose_one(rig, at(WIN, "09:10")) == State.ARMED
    assert _lose_one(rig, at(WIN, "09:20")) == State.LOCKED_DD
    assert rig.events("closed")[-1]["consec_losses"] == 3
    assert rig.warm(at(WIN + timedelta(days=1), "09:00")) == State.ARMED
    assert rig.gk.consec == 0


def test_a_win_resets_the_loss_streak(rig):
    _lose_one(rig, at(WIN, "09:00"))
    _lose_one(rig, at(WIN, "09:10"))
    now = at(WIN, "09:20")
    rig.warm(now)
    _, fill = rig.gk.submit(rig.intent(now), now)
    rig.tick(now + timedelta(seconds=1), fill.tp + 0.01)
    assert rig.gk.consec == 0 and rig.gk.state == State.ARMED


# ---- gate 5: spread ------------------------------------------------------------------------
def test_spread_gates(rig):
    now = at(WIN, "09:00")
    rig.tick(now, 2650.0)
    assert "warming up" in rig.gk.check(rig.intent(now), now).reason

    rig.warm(now, spread=0.20)
    rig.mt5.set_tick(2650.0, 2650.31, now)                    # 0.31 > 1.5 x 0.20
    assert rig.gk.check(rig.intent(now), now).gate == "spread"
    rig.mt5.set_tick(2650.0, 2650.29, now)
    assert rig.gk.check(rig.intent(now), now).approved

    rig.warm(now + timedelta(minutes=20), spread=0.30)
    rig.mt5.set_tick(2650.0, 2650.36, now + timedelta(minutes=20))    # 36 pts > 35 max, though < 1.5 x median
    d = rig.gk.check(rig.intent(now + timedelta(minutes=20)), now + timedelta(minutes=20))
    assert d.gate == "spread" and "max" in d.reason


# ---- gate 6: sizing ------------------------------------------------------------------------
def test_fixed_fractional_size(rig):
    now = at(WIN, "09:00")
    rig.warm(now)
    # 0.5% of 100k = 500; 2.00 stop = 200/lot + 7 commission -> 2.415 -> 2.41
    assert rig.gk.check(rig.intent(now, sl=2.0), now).volume == pytest.approx(2.41)


def test_quarter_kelly_scales_down_and_rejects_no_edge(rig):
    now = at(WIN, "09:00")
    rig.warm(now)
    # b = 1.5, p = 0.41: f* = 0.41 - 0.59/1.5 = 0.01667; quarter = 0.4167% < 0.5% cap
    assert rig.gk.check(rig.intent(now, prob=0.41), now).volume == pytest.approx(2.01)
    assert rig.gk.check(rig.intent(now, prob=0.80), now).volume == pytest.approx(2.41)   # capped at 0.5%
    assert "no edge" in rig.gk.check(rig.intent(now, prob=0.35), now).reason


def test_size_shrinks_to_fit_drawdown_headroom(rig):
    now = at(WIN, "09:00")
    rig.warm(now)                                             # baseline 100_000, floor 98_000
    rig.mt5.balance = 98_500                                  # 500 headroom
    # worst case per lot = 200 x 1.5 slippage + 7 = 307 -> 500 / 307 = 1.628 -> 1.62
    assert rig.gk.check(rig.intent(now), now).volume == pytest.approx(1.62)
    rig.mt5.balance = 98_002
    assert "below broker minimum" in rig.gk.check(rig.intent(now), now).reason


def test_stop_must_be_atr_scaled(rig):
    now = at(WIN, "09:00")
    rig.warm(now)
    assert "ATR" in rig.gk.check(rig.intent(now, sl=0.5, atr=2.0), now).reason
    assert "ATR" in rig.gk.check(rig.intent(now, sl=9.0, atr=2.0), now).reason


def test_one_position_at_a_time(rig):
    now = at(WIN, "09:00")
    rig.warm(now)
    assert rig.gk.submit(rig.intent(now), now)[1]
    rig.gk.state = State.ARMED                                # even if state were stale
    assert rig.gk.check(rig.intent(now), now).gate == "sizing"
    assert len(rig.mt5.positions) == 1


# ---- end of day ----------------------------------------------------------------------------
def test_hard_flatten_at_cutoff_closes_positions_and_orders(rig):
    now = at(WIN, "16:00")
    rig.warm(now)
    assert rig.gk.submit(rig.intent(now, sl=8.0, atr=2.0, tp=8.0), now)[1]
    rig.mt5.add_order()
    assert rig.tick(at(WIN, "20:29"), 2650.0) == State.IN_POSITION
    assert rig.tick(at(WIN, "20:30"), 2650.0) == State.SLEEP
    assert not rig.mt5.positions and not rig.mt5.orders


def test_flatten_retries_until_flat(rig):
    now = at(WIN, "16:00")
    rig.warm(now)
    rig.gk.submit(rig.intent(now), now)
    rig.mt5.fail_retcodes.extend([m.TRADE_RETCODE_REJECT])
    assert rig.tick(at(WIN, "20:30"), 2650.0) == State.FLATTENING
    assert rig.mt5.positions
    assert rig.tick(at(WIN, "20:30", 1), 2650.0) == State.SLEEP
    assert not rig.mt5.positions


def test_restart_adopts_open_position(rig):
    rig.mt5.set_tick(2650.0, 2650.2, at(WIN, "09:00"))
    rig.mt5.order_send({"action": m.TRADE_ACTION_DEAL, "symbol": "XAUUSD", "volume": 0.5,
                        "type": m.ORDER_TYPE_SELL, "sl": 2655.0, "tp": 2640.0, "comment": "pre-crash"})
    rig.gk.start(at(WIN, "09:00", 5))
    assert rig.gk.state == State.IN_POSITION and rig.events("reconcile")


def test_restart_after_cutoff_flattens_leftover_position(rig):
    rig.mt5.set_tick(2650.0, 2650.2, at(WIN, "21:00"))
    rig.mt5.order_send({"action": m.TRADE_ACTION_DEAL, "symbol": "XAUUSD", "volume": 0.5,
                        "type": m.ORDER_TYPE_BUY, "comment": "pre-crash"})
    rig.gk.start(at(WIN, "21:00", 5))
    assert rig.gk.state == State.SLEEP and not rig.mt5.positions
