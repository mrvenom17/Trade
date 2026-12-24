"""Stage A grid studies, rules only (no ML), on an in-sample date range.

    python research/stage_a_study.py [--grid structural|pullback] [--from 2025-01-01] [--to 2025-12-31] [--spread 0.25]

Every signal goes through the account sim (one position at a time, 0.5% risk, daily cap and tilt
lock) with the 8% overall floor switched off, so a losing config's drawdown is measured instead of
cut short at 8%. The sim runs on the whole range and separately on each half (fresh account each),
reporting trades, net EV (R), PF and MDD for all three, plus the number of positive quarters.
Stability: `nbr_min_ev` / `nbr_mean_ev` over the config and its grid neighbours (configs that differ
in exactly one parameter). A trigger is worth a look only if both halves hold up.
Writes research/out/stage_a_<grid>_<from>_<to>.csv.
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

SETUPS = (("5m", 60), ("15m", 180))                       # timeframe, max_hold_min
FILTERS = ("none", "vwap_aligned")


def grid(name: str) -> list[dict]:
    """Each entry: the parameters that vary (reported as columns), merged into the config."""
    if name == "pullback":
        axes = {"setup": SETUPS, "trend_filter": FILTERS, "pullback_frac": (0.382, 0.5, 0.618),
                "pullback_bars": (6, 12), "sltp": ((1.5, 2.25), (1.5, 3.0), (2.0, 3.0))}
        fixed = {"trigger": "displacement_pullback"}
    elif name == "structural":
        out = []
        for trig, extra in (("asian_sweep", ({},)), ("session_orb", ({"orb_minutes": 15}, {"orb_minutes": 30}))):
            for setup, flt, sltp, e in itertools.product(SETUPS, FILTERS, ((2.0, 3.0), (1.5, 3.0)), extra):
                out.append({"trigger": trig, "setup": setup, "trend_filter": flt, "sltp": sltp,
                            "orb_minutes": e.get("orb_minutes", 0)})
        return out
    else:
        raise SystemExit(f"unknown grid {name!r}")
    return [{**fixed, **dict(zip(axes, v))} for v in itertools.product(*axes.values())]


def to_cfg(p: dict, spread: float) -> dict:
    (tf, hold), (sl, tp) = p["setup"], p["sltp"]
    rest = {k: v for k, v in p.items() if k not in ("setup", "sltp")}
    return {**load_config(), **rest, "timeframe": tf, "max_hold_min": hold, "sl_atr": sl, "tp_atr": tp,
            "spread_override": spread}


def sim(ev, mask, L, b) -> dict:
    n = int(mask.sum())
    taken, ret = simulate_account(ev["t0"][mask], ev["t1"][mask], ev["day"][mask], ev["r_net"][mask],
                                  ev["comm_r"][mask], np.full(n, np.nan), L, b)
    s = summarize(ev["r_net"][mask][taken], ret, ev["day"][mask][taken])
    return {"trades": s["trades"], "ev": s.get("ev_r", np.nan), "pf": s.get("pf", np.nan),
            "mdd": s.get("mdd_pct", np.nan), "_r": ev["r_net"][mask][taken], "_t0": ev["t0"][mask][taken]}


def evaluate(ev, L, b, mid_ts) -> dict:
    full = sim(ev, np.ones(len(ev["t0"]), dtype=bool), L, b)
    h1, h2 = sim(ev, ev["t0"] < mid_ts, L, b), sim(ev, ev["t0"] >= mid_ts, L, b)
    r, t0 = full.pop("_r"), full.pop("_t0")
    q = (t0 - t0.min()) * 4 // (t0.max() - t0.min() + 1) if len(t0) else t0
    out = {"signals": len(ev["t0"]), **full, "pos_quarters": int(sum(r[q == k].sum() > 0 for k in range(4)))}
    for name, h in (("h1", h1), ("h2", h2)):
        out.update({f"{name}_{k}": v for k, v in h.items() if not k.startswith("_")})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    ap.add_argument("--grid", default="structural", choices=("structural", "pullback"))
    ap.add_argument("--from", dest="from_", default="2025-01-01")
    ap.add_argument("--to", default="2025-12-31")
    ap.add_argument("--spread", type=float, default=0.25)
    args = ap.parse_args()

    m1 = date_range(load_m1(args.data), args.from_, args.to)
    session = load_session()
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    ts = m1["ts"].dt.epoch("s")
    mid_ts = int((ts.min() + ts.max()) // 2)
    print(f"{m1.height} M1 bars {m1['ts'].min()} → {m1['ts'].max()}, spread {args.spread}, grid {args.grid}")

    params = grid(args.grid)
    rows = []
    for p in params:
        cfg = to_cfg(p, args.spread)
        shown = {k: (f"{v[0]}/{v[1]}" if isinstance(v, tuple) else v) for k, v in p.items()}
        rows.append({**shown, **evaluate(build_events(m1, cfg, session), L, cfg["tp_atr"] / cfg["sl_atr"], mid_ts)})
    for p, r in zip(params, rows):
        group = [r] + [o for q, o in zip(params, rows) if sum(p[k] != q[k] for k in p) == 1]
        evs = np.array([g["ev"] for g in group])
        r["nbr_n"], r["nbr_min_ev"], r["nbr_mean_ev"] = len(group), np.nanmin(evs), np.nanmean(evs)

    df = pl.DataFrame(rows).sort("nbr_mean_ev", descending=True, nulls_last=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"stage_a_{args.grid}_{args.from_}_{args.to}.csv"
    df.write_csv(out)
    with pl.Config(tbl_rows=100, tbl_cols=40, tbl_width_chars=300, float_precision=3):
        print(df)
    print("wrote", out)


if __name__ == "__main__":
    main()
