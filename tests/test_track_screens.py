from datetime import date

import numpy as np

import screen_kit as sk
from nas100_ib_ivb_screen import first_close_outside, ib_setup, range_ok
from usdjpy_gotobi_screen import JP_HOLIDAYS, gotobi_dates, tokyo_business


def market(bid, spread=0.2):
    bid = np.asarray(bid, dtype=float)
    ts = np.arange(len(bid), dtype=np.int64) * 60
    a = {"ts": ts}
    for x, k in (("o", 0.0), ("h", 0.3), ("l", -0.3)):
        a[f"bid_{x}"] = bid + k
        a[f"ask_{x}"] = bid + k + spread
    return a


def test_buy_stop_entry_target_and_time_exit_with_r_unit():
    a = market([100, 100.5, 101.2, 102.0, 103.5, 103.0])
    # buy stop 101: ask high reaches it on bar 1 (100.5 + 0.3 + 0.2) -> fill 101; stop 100 (R 1), target 103
    res = sk.run(sk.trades([0], 1, 100.0, 103.0, 10**9, 101.0, sk.STOP, 10**9), a)
    assert np.isclose(res["e"][0], 101.0) and res["t_in"][0] == 60 and res["why"][0] == 2 and np.isclose(res["r"][0], 2.0)
    # short at market, no stop, time exit at bar 3 open (ask 102.2); 1R = 1.0 by r_unit
    res = sk.run(sk.trades([0], -1, deadline=180, r_unit=1.0), a)
    assert res["why"][0] == 0 and np.isclose(res["r"][0], 100.0 - 102.2)


def test_spread_scaling_and_bh():
    a = market([100, 100], spread=0.2)
    w = sk.widen(a, 1.5)
    assert np.allclose(w["ask_o"] - w["bid_o"], 0.3) and np.allclose((w["ask_o"] + w["bid_o"]) / 2, 100.1)
    assert np.allclose(sk.bh_q([0.01, 0.04, 0.03, 0.5]), [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])


def test_ib25_uses_the_second_extreme_and_range_filter_is_causal():
    h = np.array([[10, 11, 12, 13.0], [13, 12, 11, 10.0]])
    l = np.array([[5, 6, 7, 8.0], [8, 7, 6, 5.0]])
    s = ib_setup(h, l)                          # day 0: low first, high second -> long; day 1 mirror
    assert s["side"].tolist() == [1, -1]
    assert np.allclose(s["entry"], [13 - 0.25 * 8, 5 + 0.25 * 8]) and np.allclose(s["mid"], [9, 9])
    assert np.allclose(s["target"], [13, 5])
    r = np.r_[np.ones(20), 2.5, 1.9]
    assert range_ok(r).tolist()[20:] == [False, True]          # 2.5 > 2 x median(1); day 21 still uses 20 prior
    k, side = first_close_outside(np.array([[1, 1, 3, 0.0]]), np.array([2.0]), np.array([0.5]), 1, 3)
    assert (k[0], side[0]) == (2, 1)


def test_tokyo_calendar_and_gotobi_rolling():
    assert date(2024, 2, 23) in JP_HOLIDAYS and date(2026, 9, 22) in JP_HOLIDAYS    # Emperor; citizens' holiday
    assert not tokyo_business(date(2024, 12, 31)) and not tokyo_business(date(2025, 1, 3))
    g = set(gotobi_dates(2024, 2024))
    # Feb 2024: 25th Sun -> 24 Sat -> 23 holiday -> Thu 22; month-end 29 (Thu); no 30th
    assert date(2024, 2, 22) in g and date(2024, 2, 29) in g and date(2024, 2, 23) not in g
    assert date(2024, 3, 8) in g and date(2024, 3, 29) in g        # 10th Sun -> Fri 8th; 30/31 weekend -> Fri 29
    assert all(tokyo_business(d) for d in g)
