"""Causal regime diagnostic: bucket a Stage A setup's trades by pre-session regime terciles.

    python research/regime_study.py [--from 2025-01-01] [--to 2025-12-31] [--spread 0.25]

Daily bars are trading days (17:00 New York reset) built from M1 mid prices. Every metric for a
trade on day D uses only data available before London opens on D:
  vol_ratio   ATR(5d) / ATR(20d), simple means of daily true range over days D-5.. / D-20..D-1
  trend_eff   |C[D-1] - C[D-6]| / sum |C[i] - C[i-1]| for i in D-5..D-1 (1 = straight line)
  asian_comp  (Asian high - low, 00:00-07:00 UTC on the trade's UTC date) / ATR(14d) over D-14..D-1
Tercile cutoffs come from the distribution over all trading days in the range (not over trades),
the same cutoffs for both halves. ponytail: in-sample cutoffs are fine for a diagnostic; a live
filter would need cutoffs fitted on past data only.
Trades are the ones the account sim takes, a fresh account for each half (as in stage_a_study.py).
Days without 20 prior trading days get no bucket and are counted separately.
"""
import argparse
import dataclasses
from pathlib import Path

import numpy as np
import polars as pl

from backtest import load_m1, profit_factor, simulate_account
from msle.config import load_risk, load_session
from msle.features import rolling_mean, trading_day_ids
from stage_a_study import to_cfg
from walk_forward import OUT, apply_spread_override, build_events, date_range

SETUPS = {
    "session_orb 5m/60 30m vwap_aligned 2.0/3.0": {"trigger": "session_orb", "setup": ("5m", 60), "orb_minutes": 30,
                                                    "trend_filter": "vwap_aligned", "sltp": (2.0, 3.0)},
    "asian_sweep 15m/180 none 1.5/3.0": {"trigger": "asian_sweep", "setup": ("15m", 180), "trend_filter": "none",
                                         "sltp": (1.5, 3.0)},
}
METRICS = ("vol_ratio", "trend_eff", "asian_comp")


def _lag_mean(x, n):
    """Mean of x over the n values before each index (NaN until there are n)."""
    return np.r_[np.nan, rolling_mean(x, n)[:-1]]


def regimes(m1: pl.DataFrame) -> tuple[dict, dict]:
    """({trading day id: metrics}, {utc day: asian range}) from M1 mid prices."""
    ts = m1["ts"].dt.epoch("s").to_numpy().astype(np.int64)
    mid = {f: ((m1[f"bid_{f}"] + m1[f"ask_{f}"]) / 2).to_numpy() for f in "ohlc"}
    d = pl.DataFrame({"day": trading_day_ids(ts), "utc": ts // 86400, "min": (ts % 86400) // 60, **mid})
    daily = d.group_by("day", maintain_order=True).agg(h=pl.col("h").max(), l=pl.col("l").min(),
                                                        c=pl.col("c").last()).sort("day")
    h, l, c = (daily[k].to_numpy() for k in "hlc")
    pc = np.r_[np.nan, c[:-1]]
    tr = np.where(np.isnan(pc), h - l, np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))))
    absdiff = np.abs(np.diff(c, prepend=c[0]))                    # day 0 is never inside a window used below
    num = np.abs(np.r_[np.full(6, np.nan), c[5:-1] - c[:-6]])[: len(c)]          # |C[D-1] - C[D-6]|
    den = _lag_mean(absdiff, 5) * 5
    out = {"day": daily["day"].to_numpy(), "vol_ratio": _lag_mean(tr, 5) / _lag_mean(tr, 20),
           "trend_eff": num / den, "atr14": _lag_mean(tr, 14), "warm": _lag_mean(tr, 20),
           "prev_h": np.r_[np.nan, h[:-1]], "prev_l": np.r_[np.nan, l[:-1]], "prev_c": pc}
    asian = d.filter(pl.col("min") < 420).group_by("utc").agg(r=pl.col("h").max() - pl.col("l").min())
    return out, dict(zip(asian["utc"].to_list(), asian["r"].to_list()))


def stats(r) -> dict:
    return {"n": len(r), "ev": float(r.mean()) if len(r) else np.nan, "pf": profit_factor(r) if len(r) else np.nan}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    ap.add_argument("--from", dest="from_", default="2025-01-01")
    ap.add_argument("--to", default="2025-12-31")
    ap.add_argument("--spread", type=float, default=0.25)
    args = ap.parse_args()

    m1 = apply_spread_override(date_range(load_m1(args.data), args.from_, args.to), args.spread)
    session = load_session()
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    ts = m1["ts"].dt.epoch("s")
    mid_ts = int((ts.min() + ts.max()) // 2)
    reg, asian = regimes(m1)
    day_ix = {int(dd): i for i, dd in enumerate(reg["day"])}
    warm = np.isfinite(reg["warm"])
    # Day-level distribution of asian_comp: the trading day D's UTC date is the day after its 17:00 NY start,
    # i.e. the UTC date of D's London open. trading_day_ids counts from 1970-01-01 17:00 NY, so day id D
    # starts on UTC date D (evening) and its London session is on UTC date D + 1.
    day_asian = np.array([asian.get(int(dd) + 1, np.nan) for dd in reg["day"]]) / reg["atr14"]
    cuts = {}
    for m, vals in (("vol_ratio", reg["vol_ratio"]), ("trend_eff", reg["trend_eff"]), ("asian_comp", day_asian)):
        v = vals[warm & np.isfinite(vals)]
        cuts[m] = np.quantile(v, [1 / 3, 2 / 3])
    print(f"{warm.sum()} trading days with 20 prior days; tercile cutoffs:",
          {m: [round(float(x), 3) for x in c] for m, c in cuts.items()})

    rows = []
    for name, p in SETUPS.items():
        cfg = to_cfg(p, args.spread)
        ev = build_events(m1, cfg, session)
        b = cfg["tp_atr"] / cfg["sl_atr"]
        for half, mask in (("H1", ev["t0"] < mid_ts), ("H2", ev["t0"] >= mid_ts)):
            n = int(mask.sum())
            taken, _ = simulate_account(ev["t0"][mask], ev["t1"][mask], ev["day"][mask], ev["r_net"][mask],
                                        ev["comm_r"][mask], np.full(n, np.nan), L, b)
            r = ev["r_net"][mask][taken]
            t0, day = ev["t0"][mask][taken], ev["day"][mask][taken]
            i = np.array([day_ix[int(dd)] for dd in day])
            vals = {"vol_ratio": reg["vol_ratio"][i], "trend_eff": reg["trend_eff"][i],
                    "asian_comp": np.array([asian.get(int(t) // 86400, np.nan) for t in t0]) / reg["atr14"][i]}
            ok = warm[i]
            rows.append({"setup": name, "half": half, "metric": "ALL", "bucket": "all", **stats(r)})
            rows.append({"setup": name, "half": half, "metric": "ALL", "bucket": "no history", **stats(r[~ok])})
            for m in METRICS:
                bucket = np.digitize(vals[m], cuts[m])
                for k, lab in enumerate(("Low", "Mid", "High")):
                    rows.append({"setup": name, "half": half, "metric": m, "bucket": lab,
                                 **stats(r[ok & np.isfinite(vals[m]) & (bucket == k)])})

    df = pl.DataFrame(rows)
    wide = (df.filter(pl.col("half") == "H1").drop("half").rename({"n": "h1_n", "ev": "h1_ev", "pf": "h1_pf"})
            .join(df.filter(pl.col("half") == "H2").drop("half").rename({"n": "h2_n", "ev": "h2_ev", "pf": "h2_pf"}),
                  on=["setup", "metric", "bucket"], maintain_order="left"))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"regime_{args.from_}_{args.to}.csv"
    wide.write_csv(out)
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=200, float_precision=3, fmt_str_lengths=50):
        print(wide)
    print("wrote", out)


if __name__ == "__main__":
    main()
