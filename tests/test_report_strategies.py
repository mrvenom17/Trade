import numpy as np

from report_strategies_screen import resolve


def bars(o, h, l):
    ts = np.arange(len(o), dtype=np.int64) * 60
    o, h, l = (np.asarray(x, dtype=np.float64) for x in (o, h, l))
    return ts, o, h, l, o + 0.1, h + 0.1, l + 0.1          # ask = bid + 0.1


def call(ts, bo, bh, bl, ao, ah, al, side, stop_d, tgt_r=0.0, deadline=10**9, limit=np.nan, fill_by=0):
    one = lambda v, dt: np.array([v], dtype=dt)            # noqa: E731
    return resolve(one(0, np.int64), one(side, np.int64), one(stop_d, np.float64), one(tgt_r, np.float64),
                   one(deadline, np.int64), one(limit, np.float64), one(fill_by, np.int64),
                   ts, bo, bh, bl, ao, ah, al)


def test_long_market_stop_gap_and_deadline():
    b = bars([100, 100, 98], [100.5, 100.5, 98], [99.8, 99.5, 97])
    e, x, _, _ = call(*b, side=1, stop_d=1.0)               # buy at ask 100.1, stop 99.1; bar 2 gaps to 98
    assert np.isclose(e[0], 100.1) and np.isclose(x[0], 98.0)
    e, x, _, tx = call(*b, side=1, stop_d=5.0, deadline=120)   # deadline exit at bar 2 open (bid)
    assert np.isclose(x[0], 98.0) and tx[0] == 120


def test_short_limit_fill_then_target_not_on_fill_bar():
    b = bars([100, 100.4, 100, 99], [100.2, 101, 100.1, 99.1], [99.9, 100.3, 98.9, 98.0])
    # sell limit 100.5 fills on bar 1 (bid high 101); stop 101.5; target 1R = 99.5 hit on bar 2 (ask low 99.0)
    e, x, t_in, _ = call(*b, side=-1, stop_d=1.0, tgt_r=1.0, limit=100.5, fill_by=10**9)
    assert np.isclose(e[0], 100.5) and t_in[0] == 60 and np.isclose(x[0], 99.5)
