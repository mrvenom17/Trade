import math
from datetime import UTC, datetime

import numpy as np
import pytest

from msle.features import (FEATURES, GK_K, OB_CAP, WARMUP_BARS, atr, bar_features, garman_klass, ob_distances,
                           session_vwap, trading_day_ids, vectors)
from msle.strategies.displacement import sides


def ts(y, mo, d, h, mi=0):
    return int(datetime(y, mo, d, h, mi, tzinfo=UTC).timestamp())


def random_bars(n=1500, seed=1, t0=ts(2027, 1, 11, 0)):
    rng = np.random.default_rng(seed)
    c = 2650 + np.cumsum(rng.normal(0, 0.8, n))
    o = np.r_[c[0], c[:-1]] + rng.normal(0, 0.1, n)
    h = np.maximum(o, c) + rng.exponential(0.4, n)
    l = np.minimum(o, c) - rng.exponential(0.4, n)
    vol = rng.choice([0.0, 1.0, 3.0], n, p=[0.2, 0.5, 0.3])
    return {"ts": t0 + 300 * np.arange(n, dtype=np.int64), "o": o, "h": h, "l": l, "c": c,
            "spread": rng.uniform(0.2, 0.6, n), "volume": vol}


def test_garman_klass_formula():
    v = garman_klass([100.0], [110.0], [90.0], [105.0])[0]
    assert v == pytest.approx(0.5 * math.log(110 / 90) ** 2 - GK_K * math.log(1.05) ** 2)
    assert (garman_klass(*(random_bars()[k] for k in "ohlc")) >= 0).all()


def test_atr_on_constant_range():
    n = 30
    a = atr(np.full(n, 101.0), np.full(n, 99.0), np.full(n, 100.0), 14)
    assert np.isnan(a[:13]).all() and np.allclose(a[13:], 2.0)


def test_vwap_zero_volume_falls_back_to_equal_weight():
    h, l, c = np.array([102.0, 104.0, 106.0]), np.array([98.0, 100.0, 102.0]), np.array([100.0, 102.0, 104.0])
    day = np.zeros(3, dtype=np.int64)
    tp = (h + l + c) / 3
    assert np.allclose(session_vwap(h, l, c, np.zeros(3), day), np.cumsum(tp) / [1, 2, 3])
    # zero-volume bars after volume has traded carry no weight; NaN volume is treated as 0
    v = session_vwap(h, l, c, np.array([0.0, 2.0, np.nan]), day)
    assert np.allclose(v, [tp[0], tp[1], tp[1]]) and np.isfinite(v).all()


def test_vwap_resets_at_5pm_new_york():
    t = np.array([ts(2027, 1, 13, 21, 55), ts(2027, 1, 13, 22, 0)])        # 16:55 / 17:00 New York
    assert trading_day_ids(t)[1] == trading_day_ids(t)[0] + 1
    t = np.array([ts(2027, 7, 14, 20, 55), ts(2027, 7, 14, 21, 0)])        # summer: 21:00 UTC
    assert trading_day_ids(t)[1] == trading_day_ids(t)[0] + 1
    h = l = c = np.array([100.0, 200.0])
    assert session_vwap(h, l, c, np.ones(2), trading_day_ids(t))[1] == pytest.approx(200.0)


def test_time_encoding_uses_bar_close():
    b = random_bars(n=200, t0=ts(2027, 1, 13, 5, 55))                       # first bar closes 06:00 UTC
    f = bar_features(b)
    assert f["tod_sin"][0] == pytest.approx(1.0) and f["tod_cos"][0] == pytest.approx(0.0, abs=1e-12)


def test_order_block_known_at_fvg_bar_and_retired_on_mitigation():
    n0 = 20
    o = [100.0] * n0
    c = [100.0] * n0
    h = [100.5] * n0
    l = [99.5] * n0
    #        bearish OB     displacement   FVG bar         holds above    dips into zone
    o += [100.2,          99.8,          104.0,          104.5,         103.0]
    c += [99.8,           104.0,         104.5,          104.6,         102.0]
    h += [100.4,          104.2,         104.8,          105.0,         103.2]
    l += [99.6,           99.7,          101.0,          103.0,         100.3]
    o, h, l, c = map(np.array, (o, h, l, c))
    a = atr(h, l, c, 14)
    bull, bear = ob_distances(o, h, l, c, a, k=1.5)
    disp, fvg, hold, dip = n0 + 1, n0 + 2, n0 + 3, n0 + 4
    assert bull[disp] == OB_CAP                       # not known until the FVG bar closes
    assert bull[fvg] == pytest.approx((c[fvg] - 100.0) / a[fvg])
    assert bull[hold] == pytest.approx((c[hold] - 100.0) / a[hold])
    assert bull[dip] == OB_CAP                        # low 100.3 <= zone high 100.4: mitigated
    assert (bear == -OB_CAP).all()


def test_no_lookahead():
    b = random_bars()
    full = bar_features(b)
    for k in (300, 777, 1200):
        part = bar_features({x: v[:k] for x, v in b.items()})
        for name in full:
            np.testing.assert_allclose(part[name], full[name][:k], rtol=0, atol=1e-12, equal_nan=True, err_msg=name)


def test_live_window_matches_full_history():
    b = random_bars(n=3000)
    full = bar_features(b)
    tail = bar_features({x: v[-WARMUP_BARS:] for x, v in b.items()})
    for name in full:
        assert tail[name][-1] == pytest.approx(full[name][-1], abs=1e-9), name


def test_vectors_order_and_dtype():
    f = bar_features(random_bars())
    X = vectors(f, [500, 501], [1, -1])
    assert X.shape == (2, len(FEATURES)) and X.dtype == np.float32
    assert list(X[:, 0]) == [1.0, -1.0] and X[0, 1] == pytest.approx(f["body_atr"][500], rel=1e-6)


def test_displacement_trigger():
    o, c = np.array([100.0, 100.0, 100.0]), np.array([103.1, 96.9, 101.0])
    assert list(sides(o, c, np.array([2.0, 2.0, np.nan]), 1.5)) == [1, -1, 0]


def test_stage_a_triggers():
    from msle.strategies.displacement import fade_sides, pullback_price, sides
    o = np.array([100.0, 100.0, 100.0, 100.0])
    c = np.array([104.0, 96.0, 104.0, 101.0])
    a = np.full(4, 2.0)
    assert sides(o, c, a).tolist() == [1, -1, 1, 0]
    z = np.array([2.0, -2.0, 1.0, 3.0])                # stretched up, stretched down, not stretched, no displacement
    assert fade_sides(o, c, a, z).tolist() == [-1, 1, 0, 0]
    assert fade_sides(o, c, a, -z).tolist() == [0, 0, 0, 0]   # stretched against the body: no fade
    assert pullback_price(o, c).tolist() == [102.0, 98.0, 102.0, 100.5]


def test_asian_sweep_needs_a_break_and_a_close_back_inside():
    from msle.strategies.displacement import asian_sweep_sides
    d0 = int(datetime(2027, 1, 13, tzinfo=UTC).timestamp())           # a Wednesday, UTC midnight
    ts = d0 + 300 * np.arange(12 * 12)                                 # 5M bars 00:00–12:00
    h, l, c = np.full(len(ts), 101.0), np.full(len(ts), 99.0), np.full(len(ts), 100.0)
    at = lambda hh, mm: (hh * 60 + mm) // 5
    h[at(3, 0)], l[at(4, 0)] = 102.0, 98.0                             # Asian range 98–102
    h[at(6, 55)] = 110.0                                               # last Asian bar: part of the range
    h[at(8, 0)], c[at(8, 0)] = 111.0, 109.0                            # breaks above, closes back below: short
    h[at(9, 0)], c[at(9, 0)] = 112.0, 111.5                            # breaks and holds: no signal
    l[at(10, 0)], c[at(10, 0)] = 97.0, 99.0                            # sweeps the low, closes back in: long
    side, key = asian_sweep_sides(ts, h, l, c, 5)
    assert {int(i): int(side[i]) for i in np.flatnonzero(side)} == {at(8, 0): -1, at(10, 0): 1}
    assert key[at(8, 0)] != key[at(10, 0)]


def test_orb_first_close_outside_each_range():
    from msle.config import load_session
    from msle.strategies.displacement import first_per_key, orb_sides
    s = load_session()                                                 # windows 08:00 and 13:00 London
    d0 = int(datetime(2027, 1, 13, tzinfo=UTC).timestamp())            # winter: London = UTC
    ts = d0 + 300 * np.arange(24 * 12)
    h, l, c = np.full(len(ts), 100.5), np.full(len(ts), 99.5), np.full(len(ts), 100.0)
    at = lambda hh, mm: (hh * 60 + mm) // 5
    h[at(8, 10)], l[at(8, 20)] = 101.0, 99.0                           # 08:00–08:30 range 99–101
    c[at(8, 40)], c[at(8, 45)] = 101.5, 98.0                           # first close outside: long
    c[at(13, 15)] = 102.0                                              # inside the NY range bars: ignored
    c[at(13, 50)], h[at(13, 50)] = 98.5, 100.5                         # NY range is 99.5–100.5 (highs, not closes): short
    side, key = orb_sides(ts, h, l, c, 5, s, 30)
    first = first_per_key(np.flatnonzero(side), key)
    assert [(int(i), int(side[i])) for i in first] == [(at(8, 40), 1), (at(13, 50), -1)]
