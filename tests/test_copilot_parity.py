"""Live co-pilot signals reproduce the research trades (2020-2024 data on disk; skipped without it)."""
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from msle.copilot import ReplayFeed, load_strategies
from msle.strategies.atr_rules import signal

ROOT = Path(__file__).resolve().parents[1]
DATA, TRADES = ROOT / "research" / "data", ROOT / "research" / "out" / "trades"
CASES = [("xau_ny_mom", "five_market__xauusd__1_xau_ny_mom", "xauusd"),
         ("eurusd_fade_short", "five_market__eurusd__4_eurusd_fade_short", "eurusd"),
         ("nas100_open_mom", "five_market__usatechidxusd__2_nas100_open_mom", "usatechidxusd"),
         ("noise_area", "nas100_noise_area__band_vwap_l_s", "usatechidxusd")]
EXACT = [("usdjpy_lon_trend_mom", "five_market__usdjpy__7_usdjpy_lon_trend_mom"),
         ("gotobi_postfix_short", "usdjpy_gotobi__gotobi_postfix_short_20_pip_stop")]
FEB_2020 = int(datetime(2020, 2, 1, tzinfo=UTC).timestamp())      # the replay needs 30 days of history before t


@pytest.mark.parametrize("name,key,sym", CASES)
def test_live_signal_matches_research_trades(name, key, sym):
    if not (TRADES / f"{key}.csv").exists() or not (DATA / f"{sym}_m1_2024.parquet").exists():
        pytest.skip("research data / trade exports not on disk")
    df = pd.read_csv(TRADES / f"{key}.csv")
    if name == "noise_area":                                   # entries only: the first trade of each day + flips
        df = df[df.groupby(df["t_in"] // 86400)["t_in"].transform("min") == df["t_in"]]
    p = load_strategies().strategies[name].model_dump()
    rows = df.sample(25, random_state=7)
    for t_in, side in zip(rows["t_in"], rows["side"]):
        feed = ReplayFeed(DATA, datetime.fromtimestamp(int(t_in), UTC))
        sig = signal(name, p, feed.bars(p["symbol"]), int(t_in))
        assert sig is not None, (name, datetime.fromtimestamp(int(t_in), UTC))
        assert sig["t_signal"] == t_in and sig["side"] == side, (name, sig, t_in, side)
        assert np.isfinite(sig["stop"])


@pytest.mark.parametrize("name,key", EXACT)
def test_usdjpy_rules_match_every_research_trade_entry_stop_and_exit(name, key):
    """Every research trade (Feb 2020 on): same signal bar, side, entry fill, stop price; a time exit lands on the
    first bar at/after the live exit time and a stop exit before it."""
    if not (TRADES / f"{key}.csv").exists() or not (DATA / "usdjpy_m1_2024.parquet").exists():
        pytest.skip("research data / trade exports not on disk")
    df = pd.read_csv(TRADES / f"{key}.csv")
    df = df[df["t_in"] >= FEB_2020]
    p = load_strategies().strategies[name].model_dump()
    assert p["symbol"] == "USDJPY.pro" and p["contract_size"] == 100_000 and p["min_lot"] == p["lot_step"] == 0.01
    for r in df.itertuples():
        feed = ReplayFeed(DATA, datetime.fromtimestamp(int(r.t_in), UTC))
        sig = signal(name, p, feed.bars(p["symbol"]), int(r.t_in))
        assert sig is not None, (name, datetime.fromtimestamp(int(r.t_in), UTC))
        assert (sig["t_signal"], sig["side"]) == (r.t_in, r.side)
        assert sig["entry"] == pytest.approx(r.entry, abs=1e-9) and sig["stop"] == pytest.approx(r.stop, abs=1e-9)
        if r.why == 0:
            assert 0 <= r.t_out - sig["exit_utc"] < 900, (name, r)
        else:
            assert r.t_out <= sig["exit_utc"], (name, r)
    assert len(df) > 150


@pytest.mark.parametrize("name,key", EXACT)
def test_usdjpy_rules_fire_on_no_day_the_research_did_not_trade(name, key):
    """The reverse: replay every weekday Feb 2020 - Dec 2024 after the entry window; live signals == research trades."""
    if not (TRADES / f"{key}.csv").exists() or not (DATA / "usdjpy_m1_2024.parquet").exists():
        pytest.skip("research data / trade exports not on disk")
    from datetime import date, time, timedelta                                   # noqa: PLC0415

    from msle.features import NY                                                  # noqa: PLC0415
    want = set(pd.read_csv(TRADES / f"{key}.csv")["t_in"].pipe(lambda s: s[s >= FEB_2020]))
    p = load_strategies().strategies[name].model_dump()
    got, d = set(), date(2020, 2, 3)
    while d <= date(2024, 12, 31):
        if d.weekday() < 5:
            t = (datetime(d.year, d.month, d.day, 1, 0, tzinfo=UTC) if name == "gotobi_postfix_short"
                 else datetime.combine(d, time(6, 1), NY).astimezone(UTC))
            if (sig := signal(name, p, ReplayFeed(DATA, t).bars(p["symbol"]), int(t.timestamp()))) is not None:
                got.add(sig["t_signal"])
        d += timedelta(days=1)
    assert got == want, (sorted(got - want)[:5], sorted(want - got)[:5])
