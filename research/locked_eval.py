"""Locked out-of-sample evaluation of the two pre-committed session_orb rules on 2020-2024.

    python research/locked_eval.py [--data research/data/xauusd_m1_2020.parquet ...]

Everything here was fixed on 2026-12-24 from 2025-only research, before any 2020-2024 data existed.
Do not edit the rules, the setup or the pass criteria after looking at the output: a change means
a new experiment, and 2020-2024 is then no longer a clean test for it.

Setup: session_orb, 5M bars, 60 min max hold, 30 min opening range, vwap_aligned, SL/TP 2.0/3.0 ATR,
constant spread 0.25 (the history is bid-only), $7/lot, 2020-01-01..2024-12-31 only.
Events need the causal context features, so the first ~21 trading days of 2020 have none (all rules).

  every signal   take every session_orb signal.
  trend_eff      take a signal only if the prior 5-day trend efficiency is in [0.38, 0.82]
                 (the middle quintiles of 2025's trading days).
  logreg         walk-forward meta-labeler: logreg (StandardScaler + LogisticRegression, C=1) on
                 FEATURES + CONTEXT; rolling 6 months train → 1 month test, 24h purge + embargo; take
                 when p > (1 + c_R) / (1 + b). Its first test month starts ~6 months into 2020, so it
                 is compared with "every signal" on the same months.

Each calendar year gets a fresh account sim (one position at a time, 0.5% risk, daily cap and tilt
lock, 8% overall floor off so drawdowns are measured, not cut short).

PASS criteria for a rule, all required (pooled 2020-2024 trades unless stated):
  1. net EV > 0 with t = EV / (sd / sqrt(n)) >= 2.0
  2. profit factor >= 1.10
  3. EV above "every signal" on the same months
  4. EV > 0 in at least 3 of the 5 calendar years (logreg: of the years it trades)
  5. every year's max drawdown < 8% (the prop firm's overall floor)
"""
import argparse
import dataclasses
from pathlib import Path

import numpy as np
import polars as pl

from backtest import load_config, load_m1, profit_factor, simulate_account, summarize
from msle.config import load_risk, load_session
from stage_a_study import to_cfg
from walk_forward import OUT, build_events, date_range, walk_forward

START, END = "2020-01-01", "2024-12-31"
SETUP = {"trigger": "session_orb", "setup": ("5m", 60), "orb_minutes": 30, "trend_filter": "vwap_aligned",
         "sltp": (2.0, 3.0)}
SPREAD = 0.25
TREND_EFF = (0.38, 0.82)
LOGREG = {"model": "logreg", "threshold": "breakeven", "context_features": True, "exclude_features": [],   # as locked
          "logreg": {"C": 1.0, "max_iter": 2000},
          "train": "6mo", "test": "1mo", "embargo_h": 24}


def locked_config() -> dict:
    return {**to_cfg(SETUP, SPREAD), **LOGREG}


def rule_masks(ev: dict, cfg: dict) -> dict:
    """{rule: (selected mask, comparison mask)} over the events."""
    every = np.ones(len(ev["t0"]), dtype=bool)
    te = ev["trend_eff"]
    oos, _ = walk_forward(ev, cfg)
    tested = np.zeros(len(every), dtype=bool)
    tested[oos["i"].to_numpy()] = True
    took = np.zeros(len(every), dtype=bool)
    took[oos.filter("take")["i"].to_numpy()] = True
    return {"every signal": (every, every),
            "trend_eff": (np.isfinite(te) & (te >= TREND_EFF[0]) & (te <= TREND_EFF[1]), every),
            "logreg": (took, tested),
            "every signal (logreg months)": (tested, tested)}


def year_stats(ev, sel, L, b, years) -> dict:
    """Per calendar year: fresh account sim of the selected events."""
    yr = pl.from_epoch(pl.Series(ev["t0"]), time_unit="s").dt.year().to_numpy()
    out = {}
    for y in years:
        m = sel & (yr == y)
        n = int(m.sum())
        if not n:
            out[y] = {"trades": 0}
            continue
        taken, ret = simulate_account(ev["t0"][m], ev["t1"][m], ev["day"][m], ev["r_net"][m], ev["comm_r"][m],
                                      np.full(n, np.nan), L, b)
        out[y] = {**summarize(ev["r_net"][m][taken], ret, ev["day"][m][taken]), "_r": ev["r_net"][m][taken]}
    return out


def verdict(stats: dict, base: dict, years) -> tuple[dict, list[str]]:
    r = np.concatenate([s["_r"] for s in stats.values() if s["trades"]]) if any(s["trades"] for s in stats.values()) \
        else np.zeros(0)
    rb = np.concatenate([s["_r"] for s in base.values() if s["trades"]]) if any(s["trades"] for s in base.values()) \
        else np.zeros(0)
    n = len(r)
    ev = float(r.mean()) if n else float("nan")
    t = float(ev / (r.std(ddof=1) / np.sqrt(n))) if n > 1 and r.std() > 0 else float("nan")
    pf = profit_factor(r) if n else float("nan")
    active = [y for y in years if stats[y]["trades"]]
    pos = sum(stats[y]["ev_r"] > 0 for y in active)
    worst = max((stats[y]["mdd_pct"] for y in active), default=float("nan"))
    pooled = {"trades": n, "ev_r": ev, "t": t, "pf": pf, "base_ev_r": float(rb.mean()) if len(rb) else float("nan"),
              "pos_years": f"{pos}/{len(active)}", "worst_mdd_pct": worst}
    fails = []
    if not (ev > 0 and t >= 2.0):
        fails.append(f"EV {ev:+.3f}R at t={t:.2f} (needs > 0 and t >= 2)")
    if not pf >= 1.10:
        fails.append(f"PF {pf:.2f} < 1.10")
    if not ev > pooled["base_ev_r"]:
        fails.append(f"EV not above every signal on the same months ({pooled['base_ev_r']:+.3f}R)")
    if not pos >= min(3, len(active)) or not active:
        fails.append(f"positive in {pos} of {len(active)} years (needs 3)")
    if not worst < 8.0:
        fails.append(f"worst yearly MDD {worst:.1f}% >= 8%")
    return pooled, fails


def evaluate(m1: pl.DataFrame, years, session=None, cfg=None) -> tuple[pl.DataFrame, dict]:
    cfg = cfg or locked_config()
    session = session or load_session()
    ev = build_events(m1, cfg, session)
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    b = cfg["tp_atr"] / cfg["sl_atr"]
    masks = rule_masks(ev, cfg)
    stats = {name: year_stats(ev, sel, L, b, years) for name, (sel, _) in masks.items()}
    rows = []
    for name, per in stats.items():
        for y in years:
            s = per[y]
            rows.append({"rule": name, "year": str(y), "trades": s["trades"], "ev_r": s.get("ev_r"), "pf": s.get("pf"),
                         "mdd_pct": s.get("mdd_pct"), "total_pct": s.get("total_pct")})
    verdicts = {}
    for name, base_name in (("trend_eff", "every signal"), ("logreg", "every signal (logreg months)")):
        pooled, fails = verdict(stats[name], stats[base_name], years)
        verdicts[name] = {**pooled, "pass": not fails, "fails": fails}
    for name in ("every signal", "every signal (logreg months)"):
        pooled, _ = verdict(stats[name], stats[name], years)
        rows.append({"rule": name, "year": "pooled", "trades": pooled["trades"], "ev_r": pooled["ev_r"],
                     "pf": pooled["pf"], "mdd_pct": pooled["worst_mdd_pct"], "total_pct": None})
    for name, v in verdicts.items():
        rows.append({"rule": name, "year": "pooled", "trades": v["trades"], "ev_r": v["ev_r"], "pf": v["pf"],
                     "mdd_pct": v["worst_mdd_pct"], "total_pct": None})
    return pl.DataFrame(rows), verdicts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    args = ap.parse_args()
    m1 = date_range(load_m1(args.data), START, END)
    years = tuple(range(int(START[:4]), int(END[:4]) + 1))
    have = m1.group_by(pl.col("ts").dt.year().alias("y")).agg(pl.col("ts").dt.date().n_unique().alias("days"))
    days = dict(zip(have["y"].to_list(), have["days"].to_list()))
    print(f"locked evaluation {START}..{END}, spread {SPREAD}, {m1.height:,} M1 bars; trading days per year: "
          + ", ".join(f"{y}: {days.get(y, 0)}" for y in years))
    short = [y for y in years if days.get(y, 0) < 240]
    if short:
        raise SystemExit(f"incomplete history for {short} (< 240 days each): finish the download first")
    table, verdicts = evaluate(m1, years)
    with pl.Config(tbl_rows=60, float_precision=3, tbl_width_chars=160, fmt_str_lengths=40):
        print(table)
    for name, v in verdicts.items():
        print(f"\n{name}: {'PASS' if v['pass'] else 'FAIL'}  pooled {v['trades']} trades, EV {v['ev_r']:+.3f}R "
              f"(t={v['t']:.2f}), PF {v['pf']:.2f}, every signal {v['base_ev_r']:+.3f}R, positive years {v['pos_years']}, "
              f"worst yearly MDD {v['worst_mdd_pct']:.1f}%")
        for f in v["fails"]:
            print("   -", f)
    OUT.mkdir(parents=True, exist_ok=True)
    table.write_csv(OUT / "locked_eval_2020_2024.csv")
    print("wrote", OUT / "locked_eval_2020_2024.csv")


if __name__ == "__main__":
    main()
