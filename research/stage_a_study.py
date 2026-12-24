"""Stage A grid study on displacement_pullback, rules only (no ML), on an in-sample date range.

    python research/stage_a_study.py [--data ...] [--from 2025-01-01] [--to 2025-12-31] [--spread 0.25]

Every signal goes through the account sim (one position at a time, 0.5% risk, daily cap and tilt
lock) with the 8% overall floor switched off, so a losing config's drawdown is measured instead of
cut short at 8%. Per config: trades, net EV (R), PF, MDD, EV in each half of the range and the
number of positive quarters. Stability: `nbr_min_ev` / `nbr_mean_ev` over the config and its grid
neighbours (one parameter one step away; any other SL/TP pair or fill window counts as one step).
A plateau is a config whose neighbours are positive too, not a lone best cell.
Writes research/out/stage_a_<from>_<to>.csv.
"""
import argparse
import dataclasses
import itertools
from pathlib import Path

import numpy as np
import polars as pl

from backtest import load_config, load_m1, simulate_account, summarize
from msle.config import load_risk, load_session
from walk_forward import OUT, build_events, date_range

FRACS = (0.382, 0.5, 0.618)
WINDOWS = (6, 12)
SLTP = ((1.5, 2.25), (1.5, 3.0), (2.0, 3.0))
FILTERS = ("none", "vwap_aligned")
SETUPS = (("5m", 60), ("15m", 180))           # timeframe, max_hold_min


def evaluate(ev, L, b, mid_ts):
    taken, ret = simulate_account(ev["t0"], ev["t1"], ev["day"], ev["r_net"], ev["comm_r"],
                                  np.full(len(ev["t0"]), np.nan), L, b)
    r, t0 = ev["r_net"][taken], ev["t0"][taken]
    s = summarize(r, ret, ev["day"][taken])
    q = (t0 - t0.min()) * 4 // (t0.max() - t0.min() + 1) if len(t0) else t0
    return {"signals": len(ev["t0"]), "trades": s["trades"], "ev_r": s.get("ev_r", np.nan), "pf": s.get("pf", np.nan),
            "mdd_pct": s.get("mdd_pct", np.nan), "total_pct": s.get("total_pct", np.nan),
            "ev_h1": r[t0 < mid_ts].mean() if (t0 < mid_ts).any() else np.nan,
            "ev_h2": r[t0 >= mid_ts].mean() if (t0 >= mid_ts).any() else np.nan,
            "pos_quarters": int(sum(r[q == k].sum() > 0 for k in range(4)))}


def neighbours(a: dict, b: dict) -> bool:
    if (a["tf"], a["filter"]) != (b["tf"], b["filter"]):
        return False
    steps = (abs(FRACS.index(a["frac"]) - FRACS.index(b["frac"])), a["window"] != b["window"],
             (a["sl"], a["tp"]) != (b["sl"], b["tp"]))
    return sum(steps) == 1 and steps[0] <= 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    ap.add_argument("--from", dest="from_", default="2025-01-01")
    ap.add_argument("--to", default="2025-12-31")
    ap.add_argument("--spread", type=float, default=0.25)
    args = ap.parse_args()

    m1 = date_range(load_m1(args.data), args.from_, args.to)
    session = load_session()
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    ts = m1["ts"].dt.epoch("s")
    mid_ts = int((ts.min() + ts.max()) // 2)
    print(f"{m1.height} M1 bars {m1['ts'].min()} → {m1['ts'].max()}, spread {args.spread}")

    rows = []
    for (tf, hold), flt, frac, win, (sl, tp) in itertools.product(SETUPS, FILTERS, FRACS, WINDOWS, SLTP):
        cfg = {**load_config(), "trigger": "displacement_pullback", "timeframe": tf, "max_hold_min": hold,
               "trend_filter": flt, "pullback_frac": frac, "pullback_bars": win, "sl_atr": sl, "tp_atr": tp,
               "spread_override": args.spread}
        rows.append({"tf": tf, "hold": hold, "filter": flt, "frac": frac, "window": win, "sl": sl, "tp": tp,
                     **evaluate(build_events(m1, cfg, session), L, tp / sl, mid_ts)})
    for r in rows:
        group = [r] + [o for o in rows if neighbours(r, o)]
        evs = np.array([g["ev_r"] for g in group])
        r["nbr_n"], r["nbr_min_ev"], r["nbr_mean_ev"] = len(group), np.nanmin(evs), np.nanmean(evs)

    df = pl.DataFrame(rows).sort("nbr_mean_ev", descending=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"stage_a_{args.from_}_{args.to}.csv"
    df.write_csv(out)
    with pl.Config(tbl_rows=80, tbl_cols=30, tbl_width_chars=250, float_precision=3):
        print(df)
    print("wrote", out)


if __name__ == "__main__":
    main()
