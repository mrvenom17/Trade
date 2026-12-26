import lzma
from datetime import UTC, date, datetime

import numpy as np
import polars as pl
import pytest

from backtest import max_drawdown_pct, simulate_account, windows
from dukascopy_ingest import CANDLE, decode, merge_day
from monte_carlo import gate, simulate
from msle.config import load_risk
from walk_forward import fold_masks


def ts(*a):
    return int(datetime(*a, tzinfo=UTC).timestamp())


# ---- ingest --------------------------------------------------------------------------------
def candles(rows):
    return np.array(rows, dtype=CANDLE)


def test_bi5_decode_roundtrip():
    rows = candles([(0, 2640835, 2640755, 2640585, 2641155, 0.0285), (60, 2640755, 2641215, 2640555, 2641398, 0.0261)])
    blob = lzma.compress(rows.tobytes(), format=lzma.FORMAT_ALONE)
    assert np.array_equal(decode(blob, CANDLE), rows)
    assert len(decode(b"", CANDLE)) == 0


def test_merge_day_scales_drops_filler_and_computes_spread():
    bid = candles([(0, 2640000, 2641000, 2639000, 2642000, 0.5), (60, 2641000, 2641000, 2641000, 2641000, 0.0)])
    ask = candles([(0, 2640500, 2641400, 2639500, 2642500, 0.4), (60, 2641400, 2641400, 2641400, 2641400, 0.0)])
    df = merge_day(bid, ask, date(2025, 1, 6), 1000.0)
    assert df.height == 1                                     # flat zero-volume minute dropped
    row = df.row(0, named=True)
    assert row["bid_o"] == 2640.0 and row["ask_c"] == 2641.4 and row["spread"] == pytest.approx(0.4)
    assert row["ts"] == datetime(2025, 1, 6, tzinfo=UTC)


def test_bid_only_bars_are_marked_and_refused_without_a_spread_override():
    from dukascopy_ingest import is_bid_only, validate
    from walk_forward import apply_spread_override
    bid = candles([(0, 2640000, 2641000, 2639000, 2642000, 0.5), (60, 2641000, 2641000, 2641000, 2641000, 0.0),
                   (120, 2641000, 2641500, 2640800, 2641600, 0.3)])
    df = validate(merge_day(bid, None, date(2020, 1, 6), 1000.0))
    assert df.height == 2 and is_bid_only(df)                 # filler dropped, real bars kept by validate
    assert df["ask_c"].null_count() == 2 and df["spread"].null_count() == 2 and df["volume"].to_list() == pytest.approx([0.5, 0.3])
    with pytest.raises(ValueError, match="spread-override"):
        apply_spread_override(df, None)
    over = apply_spread_override(df, 0.25)
    assert (over["ask_c"] - over["bid_c"]).to_list() == pytest.approx([0.25, 0.25])
    assert not is_bid_only(validate(merge_day(bid, bid, date(2020, 1, 6), 1000.0)))


def test_symbol_divisors_and_price_range_check():
    from dukascopy_ingest import SCALE, SYMBOLS, check_prices
    assert SCALE == {"XAUUSD": 1e3, "EURUSD": 1e5, "USDJPY": 1e3, "USATECHIDXUSD": 1e3, "LIGHTCMDUSD": 1e3}
    eur = candles([(0, 112345, 112400, 112300, 112380, 1.5)])       # 1.12345 at the EURUSD divisor
    df = merge_day(eur, None, date(2021, 3, 1), SCALE["EURUSD"])
    assert df["bid_o"][0] == pytest.approx(1.12345) and check_prices(df, "EURUSD", date(2021, 3, 1)) is df
    with pytest.raises(ValueError, match="divisor"):                # read with the gold divisor: 112.3
        check_prices(merge_day(eur, None, date(2021, 3, 1), SCALE["XAUUSD"]), "EURUSD", date(2021, 3, 1))
    jpy = candles([(0, 109512, 109600, 109400, 109550, 2.0)])       # 109.512
    assert check_prices(merge_day(jpy, None, date(2021, 3, 1), SCALE["USDJPY"]), "USDJPY", date(2021, 3, 1)) is not None
    with pytest.raises(ValueError):
        check_prices(merge_day(jpy, None, date(2021, 3, 1), SCALE["EURUSD"]), "USDJPY", date(2021, 3, 1))
    assert check_prices(None, "EURUSD", date(2021, 3, 1)) is None
    assert set(SYMBOLS) == set(SCALE) and all(lo < hi for _, (lo, hi) in SYMBOLS.values())


# ---- walk-forward plumbing -----------------------------------------------------------------
def test_windows_roll_monthly():
    w = windows(ts(2025, 1, 1), ts(2025, 12, 31), "6mo", "1mo")
    assert [datetime.fromtimestamp(te0, UTC).month for _, te0, _ in w] == [7, 8, 9, 10, 11, 12]
    assert all(te1 > te0 > tr0 for tr0, te0, te1 in w)


def test_purge_and_embargo_boundaries():
    emb = 24 * 3600
    te0, te1 = ts(2025, 7, 1), ts(2025, 8, 1)
    t0 = np.array([ts(2025, 6, 1), ts(2025, 6, 29, 23), ts(2025, 6, 29, 23), ts(2025, 7, 1), ts(2025, 8, 1)])
    t1 = np.array([ts(2025, 6, 1, 1), te0 - emb - 1, te0 - emb, ts(2025, 7, 1, 1), ts(2025, 8, 1, 1)])
    train, test = fold_masks(t0, t1, ts(2025, 1, 1), te0, te1, emb)
    assert list(train) == [True, True, False, False, False]  # label ending inside the embargo is purged
    assert list(test) == [False, False, False, True, False]


# ---- account sim ---------------------------------------------------------------------------
def acct(r, day=None, prob=None, gap=3600):
    n = len(r)
    t0 = np.arange(n, dtype=np.int64) * gap
    return simulate_account(t0, t0 + 1800, np.zeros(n, dtype=np.int64) if day is None else np.array(day),
                            np.array(r, dtype=np.float64), np.zeros(n), np.full(n, np.nan) if prob is None else
                            np.array(prob, dtype=np.float64), load_risk(), 1.5)


def test_tilt_lock_stops_the_day_and_resets_next_day():
    taken, ret = acct([-1, -1, -1, 1, 1], day=[0, 0, 0, 0, 1])
    assert list(taken) == [True, True, True, False, True]
    assert ret[0] == pytest.approx(-0.005)


def test_one_position_at_a_time():
    taken, _ = acct([1, 1, 1], gap=600)                       # each trade lasts 1800 s
    assert list(taken) == [True, False, False]


def test_kelly_scales_and_skips_no_edge():
    taken, ret = acct([1.0, 1.0], prob=[0.41, 0.30], day=[0, 1])
    assert list(taken) == [True, False]
    assert ret[0] == pytest.approx(0.25 * (0.41 - 0.59 / 1.5))


def test_daily_cap_with_headroom_sizing():
    taken, ret = acct([-4.0, -1.0, -1.0], day=[0, 0, 0])      # one gap-sized loss of 2% hits the cap
    assert list(taken) == [True, False, False]
    assert max_drawdown_pct(ret) == pytest.approx(2.0)


# ---- Monte Carlo ---------------------------------------------------------------------------
def test_monte_carlo_known_cases():
    up = simulate(np.full(50, 0.002), 250, iters=500)
    assert up["mdd95_pct"] == 0 and up["ror"] == 0
    down = simulate(np.full(30, -0.005), 250, iters=500)
    assert down["mdd50_pct"] == pytest.approx((1 - 0.995 ** 30) * 100) and down["ror"] == 1.0
    a = simulate(np.random.default_rng(0).normal(0.001, 0.005, 300), 250, iters=2000, seed=3)
    assert a == simulate(np.random.default_rng(0).normal(0.001, 0.005, 300), 250, iters=2000, seed=3)


def test_promotion_gate_reasons():
    promo = {"min_oos_trades": 100, "mdd95_max_pct": 6.0, "ror_max": 0.05}
    ok, why = gate({"trades": 300, "mdd95_pct": 7.0, "ror": 0.1, "sharpe_p5": -0.2}, promo)
    assert not ok and len(why) == 3
    assert gate({"trades": 300, "mdd95_pct": 4.0, "ror": 0.01, "sharpe_p5": 0.3}, promo) == (True, [])
