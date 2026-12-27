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


# ---- rules 6-8 ------------------------------------------------------------------------------------------------
from five_market_atr_screen import (RULES, bars, before, builder, daily_trend, follow_jpy, lon_trend,  # noqa: E402
                                    rule, typ_mom)


def flat(ts, px, spread=0.0):
    return {"ts": ts, **{f"bid_{x}": px for x in "ohlc"}, **{f"ask_{x}": px + spread for x in "ohlc"}}


def test_bars_high_low_close_and_empty():
    ts = np.array([0, 60, 120, 1800], dtype=np.int64)               # bar 2 (900-1800) is empty
    m = {"h": np.array([1.0, 5, 2, 9]), "l": np.array([0.5, 1, 0, 8]), "c": np.array([0.7, 3, 1, 8.5])}
    h, l, c = bars(ts, m, np.array([0]), 3, 15)
    assert h[0, 0] == 5 and l[0, 0] == 0 and c[0, 0] == 1
    assert np.isnan(h[0, 1]) and (h[0, 2], l[0, 2], c[0, 2]) == (9, 8, 8.5)


def test_before_uses_only_bars_ended_by_t():
    ts = np.array([0, 60, 120], dtype=np.int64)
    c = np.array([1.0, 2.0, 3.0])
    assert before(ts, c, np.array([120]))[0] == 2.0                # bar 120 ends at 180: not yet known
    assert before(ts, c, np.array([180]))[0] == 3.0
    assert np.isnan(before(ts, c, np.array([180 + 301]))[0])         # stale


def test_daily_trend_prior_close_and_causal_sma():
    ts = np.array([utc(2024, 1, d, 15) for d in range(1, 16)])
    c = np.arange(15) + 1.0
    days, ref, sma = daily_trend(ts, {"c": c}, n=3)
    assert np.isnan(ref[0]) and ref[5] == c[4]                      # prior day's close
    assert np.isnan(sma[2]) and np.isclose(sma[5], c[2:5].mean())  # 3 closes ending at the prior close


def gold_day(jump_at, jump_to, after=None):
    """M1 100 from 18:00 ET (16 Jan 2024) to 14:30 ET, jumping to jump_to from jump_at (UTC)."""
    ts = np.arange(utc(2024, 1, 16, 23), utc(2024, 1, 17, 19, 30), 60, dtype=np.int64)
    px = np.where(ts >= jump_at, jump_to, 100.0)
    if after is not None:
        px = np.where(ts >= after[0], after[1], px)
    return flat(ts, px, 0.25)


def test_typ_mom_entry_ref_and_threshold():
    a = gold_day(utc(2024, 1, 17, 13, 30), 108.0)                   # 08:30 ET bar closes at 108
    days = trading_day_ids(a["ts"][:1])
    tr = typ_mom(a, days, np.array([10.0]))
    assert tr["t"].tolist() == [utc(2024, 1, 17, 13, 45)] and tr["side"].tolist() == [1]   # next open, 08:45 ET
    assert np.isclose(tr["stop"][0], 108.25 - 5.0) and tr["deadline"][0] == utc(2024, 1, 17, 19)  # 14:00 ET
    assert len(typ_mom(a, days, np.array([12.0]))["t"]) == 0       # 8 - ref(~100.2) < 0.7 x 12
    late = gold_day(utc(2024, 1, 17, 13, 30), 108.0, after=(utc(2024, 1, 17, 13, 45), 50.0))
    assert typ_mom(late, days, np.array([10.0]))["t"].tolist() == tr["t"].tolist()       # causal
    pre = gold_day(utc(2024, 1, 17, 12, 0), 108.0)                  # move before 08:00: ref has caught up a bit
    t = typ_mom(pre, days, np.array([10.0]))
    assert t["t"].tolist() == [utc(2024, 1, 17, 13, 15)]            # first watched close (08:15) -> 08:15 open
    out = gold_day(utc(2024, 1, 17, 15, 30), 108.0)                 # 10:30 ET bar is outside the window
    assert len(typ_mom(out, days, np.array([10.0]))["t"]) == 0


def test_lon_trend_needs_trend_and_cancels_on_counter_move():
    ts = np.arange(utc(2024, 1, 17, 7), utc(2024, 1, 17, 17), 60, dtype=np.int64)   # 02:00-12:00 ET
    up = flat(ts, np.where(ts >= utc(2024, 1, 17, 8, 30), 106.0, 100.0), 0.01)       # 03:30 ET bar > ref + 5
    days = trading_day_ids(ts[:1])
    ref, atr = np.array([100.0]), np.array([10.0])
    tr = lon_trend(up, days, atr, ref, np.array([99.0]))            # trend up
    assert tr["side"].tolist() == [1] and tr["t"].tolist() == [utc(2024, 1, 17, 8, 45)]
    assert tr["deadline"][0] == utc(2024, 1, 17, 16) and np.isclose(tr["stop"][0], 106.01 - 5)   # 11:00 ET
    assert len(lon_trend(up, days, atr, ref, np.array([101.0]))["t"]) == 0          # against trend -> cancel
    px = np.where(ts >= utc(2024, 1, 17, 8, 0), 94.0, 100.0)
    px = np.where(ts >= utc(2024, 1, 17, 9, 0), 106.0, px)          # down first, then up, trend up
    assert len(lon_trend(flat(ts, px, 0.01), days, atr, ref, np.array([99.0]))["t"]) == 0
    assert len(lon_trend(up, days, atr, ref, np.array([np.nan]))["t"]) == 0        # no SMA yet


def test_follow_jpy_aligned_signal_and_nas_atr_stop():
    jts = np.arange(utc(2024, 1, 17, 11), utc(2024, 1, 17, 16), 60, dtype=np.int64)
    nts = jts.copy()
    nas = flat(nts, np.full(len(nts), 17000.0), 1.5)
    days = trading_day_ids(nts[:1])
    jd, ja = days, np.array([1.0])                                  # USDJPY ATR 1.0 -> threshold 0.25
    late = flat(jts, np.where(jts >= utc(2024, 1, 17, 14), 151.0, 150.0))   # jump in the 09:00 bar itself
    assert len(follow_jpy(nas, days, np.array([200.0]), late, jd, ja)["t"]) == 0  # not known at 09:00
    j = flat(jts, np.where(jts >= utc(2024, 1, 17, 13, 30), 149.5, 150.0))   # fell 0.5 by 08:30 ET
    tr = follow_jpy(nas, days, np.array([200.0]), j, jd, ja)
    assert tr["side"].tolist() == [-1] and tr["t"].tolist() == [utc(2024, 1, 17, 14)]      # sell NAS 09:00 ET
    assert np.isclose(tr["stop"][0], 17000.0 + 100.0)               # 0.5 x NAS100 ATR (200), not USDJPY's
    assert tr["deadline"][0] == utc(2024, 1, 17, 19)                # 14:00 ET
    assert len(follow_jpy(nas, days, np.array([200.0]), j, jd, np.array([4.0]))["t"]) == 0  # 0.5 < 0.25 x 4
    assert len(follow_jpy(nas, days, np.array([200.0]), j, jd + 1, ja)["t"]) == 0          # no USDJPY ATR that day


def test_rule_table_and_builders():
    assert [r[1].split()[0] for r in RULES] == [str(i) for i in range(1, 9)]
    assert rule("8")[2] == ("USDJPY",) and rule("xau_ny_typ_mom")[0] == "XAUUSD"
    ts = np.arange(utc(2024, 1, 17, 7), utc(2024, 1, 17, 17), 60, dtype=np.int64)
    a = flat(ts, np.full(len(ts), 150.0), 0.01)
    days = trading_day_ids(ts[:1])
    for name in ("6 xau_ny_typ_mom", "7 usdjpy_lon_trend_mom", "8 nas100_follow_usdjpy"):
        assert len(builder(name, days, np.array([1.0]), {"USDJPY": a, "XAUUSD": a})(a)["t"]) == 0   # flat: no trade


from five_market_atr_screen import combine, per_day  # noqa: E402


def test_per_day_collapses_and_combine_takes_per_stream_risk():
    s = {"day": np.array([5, 5, 6]), "t_in": np.array([20, 10, 30]), "t_out": np.array([25, 15, 40]),
         "side": np.array([-1, 1, -1]), "r": np.array([0.5, -1.0, 2.0]), "sym": "X"}
    d = per_day(s)
    assert d["day"].tolist() == [5, 6] and d["r"].tolist() == [-0.5, 2.0]
    assert d["side"].tolist() == [1, -1] and d["t_in"].tolist() == [10, 30] and d["t_out"].tolist() == [25, 40]
    t0 = int(datetime(2024, 3, 4, 15, tzinfo=UTC).timestamp())
    a = {"t_in": np.array([t0]), "t_out": np.array([t0 + 60]), "r": np.array([1.0])}
    b = {"t_in": np.array([t0]), "t_out": np.array([t0 + 120]), "r": np.array([-1.0])}
    c = combine([a, b], [0.01, 0.005])
    assert np.allclose(c["rets"], [0.01, -0.005])
    assert np.isclose(c["total_pct"], (1.01 * 0.995 - 1) * 100)
    assert np.allclose(combine([a, b], 0.01)["rets"], [0.01, -0.01])
