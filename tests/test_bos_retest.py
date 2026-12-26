import numpy as np

from bos_retest_screen import daily_rules, first_touch, resolve, swings


def one(v, dt=np.float64):
    return np.array([v], dtype=dt)


def call(bo, bh, bl, side, stop, tgt_r=2.0, be_r=0.0, limit=np.nan, spread=0.0):
    ts = np.arange(len(bo), dtype=np.int64) * 60
    return resolve(one(0, np.int64), one(side, np.int64), one(stop), one(tgt_r), one(be_r), one(10**9, np.int64),
                   one(limit), one(10**9, np.int64), ts, np.asarray(bo, float), np.asarray(bh, float),
                   np.asarray(bl, float), spread)


def test_long_target_and_breakeven_stop():
    # buy 100 (stop 99 -> R 1), bar 1 reaches 101.2 (+1R): stop moves to 100; bar 2 falls to 99.5 -> out at 100
    e, x, r, _, _, why = call([100, 100.5, 100.8], [100.2, 101.2, 100.9], [99.9, 100.4, 99.5], 1, 99.0, be_r=1.0)
    assert (e[0], x[0], r[0], why[0]) == (100.0, 100.0, 1.0, 3)
    e, x, r, _, _, why = call([100, 100.5, 101.5], [100.2, 101.2, 102.3], [99.9, 100.4, 101.4], 1, 99.0)
    assert (x[0], why[0]) == (102.0, 2)                                         # no BE: 2R target
    _, x, _, _, _, why = call([100, 100.5, 101.5], [100.2, 101.2, 102.3], [99.9, 100.4, 101.4], 1, 99.0, be_r=1.0)
    assert (x[0], why[0]) == (102.0, 2)


def test_short_limit_fills_on_retest_and_stops_on_the_ask():
    # sell limit 100 fills on bar 1 (bid high 100.1); stop 100.6 is hit when ask (bid + 0.2) reaches it on bar 2
    e, x, r, t_in, _, why = call([99.5, 99.8, 100.2], [99.7, 100.1, 100.45], [99.4, 99.7, 100.1], -1, 100.6,
                                 limit=100.0, spread=0.2)
    assert (e[0], t_in[0], why[0]) == (100.0, 60, 1) and np.isclose(x[0], 100.6) and np.isclose(r[0], 0.6)


def test_swings_need_two_lower_bars_each_side():
    h = np.array([1, 2, 5, 3, 2, 6, 6, 1.0])
    l = h - 0.5
    sh, sl = swings(h, l)
    assert np.flatnonzero(sh).tolist() == [2]                                   # 6, 6 is not strict
    assert np.flatnonzero(sl).tolist() == [4]


def test_first_touch_and_daily_rules():
    ts = np.arange(5, dtype=np.int64) * 60
    h, l = np.array([1.0, 1.5, 2.1, 1.0, 3.0]), np.array([0.5, 1.0, 1.9, 0.5, 2.0])
    j = first_touch(np.array([0, 0]), np.array([2.0, 0.2]), np.array([2.5, 0.4]), np.array([True, False]), ts, h, l, 10**6)
    assert j.tolist() == [2, -1]
    # day 1: win, loss, then a third setup (blocked: max 2 and stop after the loss); day 2: loss first blocks the rest
    t_in = np.array([0, 100, 200, 1000, 1100])
    keep = daily_rules(t_in, t_in + 50, np.array([1.0, -1.0, 2.0, -1.0, 1.0]), np.array([1, 1, 1, 2, 2]))
    assert keep.tolist() == [True, True, False, True, False]
