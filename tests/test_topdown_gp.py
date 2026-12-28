"""topdown_structure_gp: non-repainting swings, No-Trade Box, Golden Pocket invalidation, 1:1 risk-free partial
math, max 2 losses a day."""
import numpy as np
import pandas as pd
import pytest

import topdown_structure_gp as td

P = td.check({})


def test_swings_never_repaint_a_prefix_sees_exactly_the_swings_confirmed_inside_it():
    rng = np.random.default_rng(5)
    c = np.cumsum(rng.normal(0, 1, 600))
    h, l = c + rng.uniform(0, 1, 600), c - rng.uniform(0, 1, 600)
    full = td.pivots(h, l, 3)
    for m in (50, 233, 400, 599):
        pre = td.pivots(h[:m], l[:m], 3)
        want = full[full["conf"] < m].reset_index(drop=True)
        pd.testing.assert_frame_equal(pre.astype(float), want.astype(float))
    assert (full["conf"] == full["j"] + 3).all()


def bars_of(closes):
    c = np.asarray(closes, float)
    return {"c": c, "t_close": np.arange(len(c)) * 100}


def piv(rows):
    return pd.DataFrame(rows, columns=["conf", "j", "kind", "price"])


def test_conflicting_4h_structure_is_a_no_trade_box_until_closes_sustain_outside():
    # HH (10 -> 12) + HL (5 -> 7) = BULL at bar 3; then LH 11 (< 12) with HL 7 kept -> NEUTRAL, box [7, 11]
    pv = piv([(0, 0, 1, 10.0), (1, 1, -1, 5.0), (2, 2, 1, 12.0), (3, 3, -1, 7.0), (5, 5, 1, 11.0)])
    b = td.bias(bars_of([9, 8, 11, 9, 10, 10, 11.5, 10.5, 11.6, 11.8, 12]), pv, confirm_closes=2)
    assert b["state"][3] == 1
    assert b["state"][5] == 0 and (b["box_lo"][5], b["box_hi"][5]) == (7.0, 11.0)
    assert b["state"][6] == 0 and b["state"][7] == 0                 # one close outside, then back in: still boxed
    assert b["state"][8] == 0 and b["state"][9] == 1                 # two consecutive closes above: BULL again
    assert np.isnan(b["box_lo"][9])


def test_golden_pocket_tap_and_invalidation_by_the_opposing_1h_zone():
    st = {"d": 1, "opp": 110.0, "zones": [(103.82, 105.0)]}         # impulse 100 -> 110: GP 0.618..0.5
    assert td.armed_step(st, 109.0, 106.0, P) == ("wait", None)
    assert td.armed_step(st, 110.2, 106.0, P)[0] == "dead_opp_1h"   # reached the zone before pulling back
    assert td.armed_step(st, 107.0, 104.5, P) == ("tap", (103.82, 105.0))
    assert td.armed_step(st, 110.5, 104.5, {**P, "invalidate_on_opposing_1h": False})[0] == "tap"
    bear = {"d": -1, "opp": 90.0, "zones": [(96.18, 95.0)]}
    assert td.armed_step(bear, 95.2, 91.0, P)[0] == "tap" and td.armed_step(bear, 93.0, 89.9, P)[0] == "dead_opp_1h"


def m1(path, spread=0.0):
    """M1 dict + ctx for manage(): one bar per price (o=h=l=c except where given as (o, h, l, c))."""
    rows = [p if isinstance(p, tuple) else (p, p, p, p) for p in path]
    o, hh, ll, c = (np.array([r[i] for r in rows], float) for i in range(4))
    n = len(rows)
    a = {"ts": 1_700_000_000 + np.arange(n) * 60}
    for k, v in zip("ohlc", (o, hh, ll, c)):
        a[f"bid_{k}"], a[f"ask_{k}"] = v, v + spread
    b5 = {"c": c, "l": ll, "h": hh}
    ctx = {"etmin": np.full(n, 600), "day": np.zeros(n, int), "last5": np.full(n, -1), "b5": b5}
    return a, ctx


def test_risk_free_at_1r_closes_half_and_keeps_the_original_stop():
    p = {**P, "defensive_be": False}
    a, ctx = m1([100, 100.5, (100.5, 101.2, 100.4, 101), 100, 99.5, (99.5, 99.5, 98.9, 99)])
    out = td.manage(a, ctx, 0, 1, 100.0, 99.0, 1.0, 2.5, p, comm=0.0)
    assert out["partial"] and out["why"] == 1 and out["r"] == pytest.approx(0.5 * 1 + 0.5 * -1)     # net 0R
    a, ctx = m1([100, (100, 101.1, 100, 101), 101.5, (101.5, 102.6, 101.4, 102.5)])
    out = td.manage(a, ctx, 0, 1, 100.0, 99.0, 1.0, 2.5, p, comm=0.0)
    assert out["why"] == 2 and out["r"] == pytest.approx(0.5 * 1 + 0.5 * 2.5)                       # 1.75R
    out = td.manage(a, ctx, 0, 1, 100.0, 99.0, 1.0, 2.5, {**p, "risk_free_at_1r": False}, comm=0.0)
    assert out["r"] == pytest.approx(2.5) and not out["partial"]
    a, ctx = m1([100, (100, 100.2, 98.5, 98.7)])                    # stop first, a gap fills at the open
    assert td.manage(a, ctx, 0, 1, 100.0, 99.0, 1.0, 2.5, p, comm=0.0)["r"] == pytest.approx(-1.0)


def test_two_losses_stop_the_day_and_a_win_stops_it_when_asked():
    assert td.outcome(-1.0) == -1 and td.outcome(0.0) == 0 and td.outcome(-0.01) == 0 and td.outcome(1.75) == 1
    assert not td.day_blocked(1, False, P) and td.day_blocked(2, False, P)
    assert td.day_blocked(0, True, P) and not td.day_blocked(0, True, {**P, "stop_after_first_win": False})
    assert not td.day_blocked(5, False, {**P, "max_losses_per_day": 0})


def test_parameters_are_validated_and_typed():
    with pytest.raises(ValueError):
        td.check({"entry_mode": "chase"})
    with pytest.raises(ValueError):
        td.check({"fib_min": 0.7, "fib_max": 0.6})
    with pytest.raises(ValueError):
        td.check({"nope": 1})
    p = td.check({"pip_size": 1, "max_losses_per_day": 3.0})
    assert isinstance(p["pip_size"], float) and isinstance(p["max_losses_per_day"], int)
    assert td.key_of("XAUUSD", td.check({})) == "topdown_gp__xauusd"
    assert td.key_of("XAUUSD", td.check({"pip_size": 1})) == "topdown_gp__xauusd__pip_size_1_0"
