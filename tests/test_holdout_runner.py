"""run_holdout_2025_2026: refusals (flag, one shot, freeze), the manifest <-> runner frozen-file list, the bid-only
guard inside the holdout, gate logic, and the 2023-2024 rehearsal reproducing the research trades exactly.
Nothing here reads 2025+ data or runs the holdout."""
import re
from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest

import prop_sim as ps
import run_holdout_2025_2026 as rh


def test_refuses_without_the_one_shot_flag():
    with pytest.raises(SystemExit, match="one shot"):
        rh.main([])


def test_refuses_a_second_run_once_the_report_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(rh, "OUT", tmp_path)
    (tmp_path / "holdout_2025_2026_report.md").write_text("done")
    with pytest.raises(SystemExit, match="exists"):
        rh.main(["--confirm-one-shot-holdout"])


def test_manifest_pins_the_freeze_commit_and_the_same_frozen_files():
    text = rh.MANIFEST.read_text()
    commit = rh.freeze_commit(text)
    assert commit.startswith("adf2a13")
    listed = re.findall(r"`([^`]+)`", text.split("## Frozen files")[1].split("##")[0])
    assert listed == rh.FROZEN
    assert rh.frozen_changes(commit) == []                        # rule code unchanged since the freeze
    assert "research/five_market_atr_screen.py" in rh.frozen_changes("5a501f7")   # an older tree differs
    with pytest.raises(SystemExit, match="freeze_commit"):
        rh.freeze_commit("no hash here")


def test_books_and_gates_match_the_manifest():
    assert {b: (s["rules"], s["risk"], s["mdd95"]) for b, s in rh.BOOKS.items()} == {
        "Book 1": (["#4", "#2", "#7", "G"], 0.25, 3.03), "Book 2": (["#1", "#4", "#2", "#7", "G"], 0.35, 4.99),
        "Book 3": (["#1", "#4", "NA", "#7", "G"], 0.35, 6.32)}
    assert rh.HOLDOUT.start == date(2025, 1, 1) and rh.HOLDOUT.end == date(2026, 12, 29)
    assert rh.EXTRA_CLOSED == {date(2025, 1, 9)}


def test_gate_logic():
    rules = pd.DataFrame({"net_R": [0.1, 0.2, -0.1, 0.05, 0.3, -0.02]})
    books = pd.DataFrame([{"book": "Book 1", "sharpe": 1.2, "total_pct_1.5x": 3.0, "mdd_pct": 2.0, "in_sample_mdd95": 3.03},
                          {"book": "Book 3", "sharpe": 0.9, "total_pct_1.5x": 3.0, "mdd_pct": 2.0, "in_sample_mdd95": 6.32}])
    prop = [{"book": "Book 1", "run": "a", "gated": True, "starts": 48, "breach_daily_%": 0.0, "breach_dd_%": 0.0,
             "breach_asset_%": 2.1}]
    g, v = rh.gates(rules, books, prop)
    assert v == {"Book 1": "FAIL", "Book 3": "FAIL"}               # asset breach; Sharpe 0.9
    assert set(g[g["result"] == "FAIL"]["gate"]) == {"G3 0% breaches (a)", "G1 Sharpe >= 1.0"}
    prop[0]["breach_asset_%"] = 0.0
    books.loc[1, "sharpe"] = 1.0
    assert rh.gates(rules, books, prop)[1] == {"Book 1": "PASS", "Book 3": "PASS"}
    rules.loc[0, "net_R"] = -0.1                                   # 3 / 6 positive: G5 fails every book
    assert set(rh.gates(rules, books, prop)[1].values()) == {"FAIL"}


def test_bid_only_bars_inside_the_holdout_window_are_refused(tmp_path):
    w = rh.Window("t", date(2025, 1, 1), date(2025, 1, 3), date(2024, 12, 30), True)
    for y, day in ((2024, 30), (2025, 2)):
        ts = pl.datetime_range(pl.datetime(y, 12 if y == 2024 else 1, day, time_zone="UTC"),
                               pl.datetime(y, 12 if y == 2024 else 1, day, 1, time_zone="UTC"), "1m", eager=True)
        n = len(ts)
        df = pl.DataFrame({"ts": ts, **{f"bid_{x}": np.full(n, 2000.0) for x in "ohlc"},
                           **{f"ask_{x}": pl.Series([None] * n, dtype=pl.Float64) for x in "ohlc"},
                           "volume": np.ones(n), "spread": pl.Series([None] * n, dtype=pl.Float64)})
        df.write_parquet(tmp_path / f"xauusd_m1_{y}.parquet")
    with pytest.raises(SystemExit, match="inside the holdout"):
        rh.load("XAUUSD", w, tmp_path)
    dry = rh.Window("t", w.start, w.end, w.warm, False)              # in-sample rehearsal: fixed spread as research
    m1 = rh.load("XAUUSD", dry, tmp_path)
    assert (m1["ask_o"] - m1["bid_o"]).max() == pytest.approx(0.25)


def test_rehearsal_reproduces_the_2023_2024_research_trades_and_leaves_the_seal(monkeypatch):
    if not all(p.exists() for s in rh.SYMS for p in rh.year_paths(s, rh.DRY)):
        pytest.skip("2022-2024 research data not on disk")
    import five_market_atr_screen as fm                            # noqa: PLC0415
    years, seal = fm.YEARS, ps.SEAL
    base, stress, _ = rh.run_rules(rh.DRY)
    assert rh.parity(base, rh.DRY) == []
    assert all(len(stress[k]["r"]) for k in base)
    assert fm.YEARS == years and ps.SEAL == seal                     # nothing leaks out of the runner
    assert min(t["t_in"].min() for t in base.values()) >= int(rh.utc(rh.DRY.start).timestamp()) - 86400
