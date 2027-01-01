"""Audit data/shadow_meta_log.jsonl (live 2027+ shadow scores joined with realized R) against the frozen promotion gate.

    PYTHONPATH=python:research python research/meta_label_report.py [--log data/shadow_meta_log.jsonl]

Frozen gate (shadow_meta_v1; a head is promotable only if every line passes; nothing is promoted automatically):
  P1  >= 200 resolved live trades scored by the head (momentum_trend + mean_reversion; Gotobi is log-only)
  P2  calibrated: Brier below the frozen training base rate's Brier, and |mean p - live win rate| <= 0.05 (p heads)
  P3  expectancy change of the 0.5x / 1.0x sizing policy (frozen calibration-median thresholds) vs Model 0:
      trading-day moving-block bootstrap 95% CI entirely above 0
  P4  sizing max drawdown (R) <= Model 0 max drawdown (R)
  P5  no instrument collapse: no symbol with >= 20 trades where sizing net R < 0 <= Model 0 net R
The filter policy (skip below the calibration 25th percentile) is reported, never gated.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import meta_label_lab as lab
from msle import shadow_meta as sm

MIN_RESOLVED, CAL_TOL, MIN_SYMBOL = 200, 0.05, 20
HEADS = {"logreg": "p_win_logreg", "gbdt": "p_win_gbdt", "huber": "expected_r"}


def joined(path: Path) -> pd.DataFrame:
    """One row per ticket: its pre-trade record + its last outcome (unresolved tickets dropped)."""
    recs = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []
    pre = pd.DataFrame([r for r in recs if r["kind"] == "pre_trade"])
    out = pd.DataFrame([r for r in recs if r["kind"] == "outcome"])
    if pre.empty or out.empty:
        return pd.DataFrame()
    pre = pre.drop_duplicates("ticket_id", keep="first")
    out = out.drop_duplicates("ticket_id", keep="last")[["ticket_id", "net_pnl_r", "pnl_usd"]]
    d = pre.merge(out, on="ticket_id")
    d["label"] = (d["net_pnl_r"] > 0).astype(int)
    d["event_start"] = d["t_signal"].astype(np.int64)
    return d.sort_values("event_start", ignore_index=True)


def audit(d: pd.DataFrame, art: dict, rng=None) -> tuple[pd.DataFrame, dict]:
    rng = rng or np.random.default_rng(lab.SEED)
    rows, verdict = [], {}
    scored = d[d["archetype"].isin(list(art["groups"]))] if len(d) else d
    for head, col in HEADS.items():
        s = scored[scored[col].notna()] if len(scored) else scored
        n = len(s)
        checks = [("P1 resolved trades >= 200", f"{n}", n >= MIN_RESOLVED)]
        if n == 0:
            rows += [{"head": head, "gate": g, "value": v, "result": "FAIL"} for g, v, _ in checks]
            verdict[head] = "FAIL"
            continue
        th = np.array([art["groups"][a]["thresholds"][head]["median"] for a in s["archetype"]])
        size = np.where(s[col].to_numpy(float) >= th, 1.0, 0.5)
        r = s["net_pnl_r"].to_numpy(float)
        if head != "huber":
            y, p = s["label"].to_numpy(), s[col].to_numpy(float)
            base = np.array([art["groups"][a]["base_rate"] for a in s["archetype"]])
            b, b0 = float(np.mean((p - y) ** 2)), float(np.mean((base - y) ** 2))
            checks.append(("P2 Brier < base rate, |mean p - win| <= 0.05",
                           f"{b:.3f} vs {b0:.3f}; {p.mean():.3f} vs {y.mean():.3f}",
                           b < b0 and abs(p.mean() - y.mean()) <= CAL_TOL))
        pt, lo, hi = lab.expectancy_ci(lab.day_frame(s["event_start"], r, size), rng)
        checks.append(("P3 sizing expectancy change CI > 0", f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]", bool(lo > 0)))
        m0, ms = lab.perf(s["event_start"], r, None), lab.perf(s["event_start"], r, size)
        checks.append(("P4 sizing MDD <= Model 0 MDD", f"{ms['mdd_R']:.2f} vs {m0['mdd_R']:.2f} R",
                       ms["mdd_R"] <= m0["mdd_R"]))
        bad = [sym for sym, g in s.assign(sr=size * r).groupby("symbol")
               if len(g) >= MIN_SYMBOL and g["sr"].sum() < 0 <= g["net_pnl_r"].sum()]
        checks.append(("P5 no instrument collapse", ", ".join(bad) or "none", not bad))
        rows += [{"head": head, "gate": g, "value": v, "result": "PASS" if ok else "FAIL"} for g, v, ok in checks]
        verdict[head] = "PASS" if all(ok for *_, ok in checks) else "FAIL"
    return pd.DataFrame(rows), verdict


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=sm.LOG)
    args = ap.parse_args(argv)
    d = joined(args.log)
    art = sm.load_model()
    print(f"{args.log}: {len(d)} resolved tickets")
    if len(d):
        print(d.groupby(["strategy", "symbol"]).agg(n=("label", "size"), win=("label", "mean"), R=("net_pnl_r", "mean"),
                                                    spread_pips_med=("spread_pips", "median")).round(3).to_string())
    g, v = audit(d, art)
    print("\n" + g.to_string(index=False))
    print("\nPromotion: " + ", ".join(f"{k} {x}" for k, x in v.items()) + " (log-only until a head passes every line)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
