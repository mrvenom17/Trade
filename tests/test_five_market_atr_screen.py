from datetime import UTC, datetime

import numpy as np

import screen_kit as sk
from five_market_atr_screen import at, closes, daily_atr, et, first_cross, momentum, morning
from msle.features import trading_day_ids


def utc(*a):
    return int(datetime(*a, tzinfo=UTC).timestamp())


def test_et_clock_is_dst_aware_and_day_ids_line_up():
    jan = trading_day_ids(np.array([utc(2024, 1, 17, 12)]))       # 07:00 ET Wed 17 Jan
    jul = trading_day_ids(np.array([utc(2024, 7, 17, 12)]))
    assert str(morning(jan[0])) == "2024-01-17" and str(morning(jul[0])) == "2024-07-17"
    assert et(jan, 2)[0] == utc(2024, 1, 17, 7) and et(jul, 2)[0] == utc(2024, 7, 17, 6)
    assert et(jan, 20, prev=True)[0] == utc(2024, 1, 17, 1)       # 20:00 ET Tue = 01:00 UTC Wed
    assert trading_day_ids(et(jan, 20, prev=True))[0] == jan[0]   # prev-eve 20:00 belongs to the same NY day


def test_daily_atr_is_causal():
    ts = np.array([utc(2024, 1, d, 15) for d in range(1, 21)] * 1)
    h = np.arange(20) + 2.0
    l = np.arange(20) + 0.0
    c = np.arange(20) + 1.0
    days, atr = daily_atr(ts, {"h": h, "l": l, "c": c}, n=3)
    assert np.isnan(atr[:4]).all() and np.allclose(atr[4:], 2.0)   # TR = 2 every day; day 0 has no prevC
    h2 = h.copy()
    h2[10] = 100                                                    # a spike on day 10
    _, atr2 = daily_atr(ts, {"h": h2, "l": l, "c": c}, n=3)
    assert atr2[10] == atr[10] and atr2[11] > atr[11]               # enters only from the next day


def test_closes_first_cross_and_cancel_first():
    ts = np.arange(0, 3600, 60, dtype=np.int64)
    c = np.r_[np.full(15, 1.0), np.full(15, 0.0), np.full(30, 3.0)]
    cl = closes(ts, c, np.array([0]), 4, 15)
    assert cl.tolist() == [[1, 0, 3, 3]]
    k, s = first_cross(cl, 2.0, 0.5)                                # the low break comes first -> cancel side -1
    assert (k[0], s[0]) == (1, -1)
    k, s = first_cross(cl, 2.0, -1.0)
    assert (k[0], s[0]) == (2, 1)
    assert at(ts, np.array([30, 10**6])).tolist() == [1, -1]


def test_momentum_rule_direction_stop_and_threshold():
    t_ref, t_chk = utc(2024, 1, 17, 1), utc(2024, 1, 17, 7)
    ts = np.arange(t_ref, utc(2024, 1, 17, 18), 60, dtype=np.int64)
    bid = np.where(ts >= t_chk, 103.0, 100.0)
    a = {"ts": ts, **{f"bid_{x}": bid for x in "ohlc"}, **{f"ask_{x}": bid + 0.2 for x in "ohlc"}}
    days = trading_day_ids(ts[:1])
    exit_t = et(days, 12)
    tr = momentum(a, days, np.array([10.0]), et(days, 20, prev=True), et(days, 2), exit_t)
    assert tr["side"].tolist() == [1] and np.isclose(tr["stop"][0], 103.2 - 5.0)   # move 3 > 0.2 x 10
    res = sk.run(tr, a)
    assert res["why"][0] == 0 and np.isclose(res["r"][0], (103.0 - 103.2) / 5.0)
    assert len(momentum(a, days, np.array([20.0]), et(days, 20, prev=True), et(days, 2), exit_t)["t"]) == 0
