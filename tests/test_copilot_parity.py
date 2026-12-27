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
