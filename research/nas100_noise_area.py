"""Locked 2020-2024 test of Noise-Area intraday momentum on USATECHIDXUSD (Nasdaq 100 CFD). Read-only.

    PYTHONPATH=python:research python research/nas100_noise_area.py [--data ...]

Reads research/data/usatechidxusd_m1_2020..2024.parquet (full BID+ASK; bid-only is refused) and refuses any
2025+ bar. Rules: python/msle/strategies/noise_area.py (paper defaults: 14-day sigma, 30-min decisions,
16:00 ET flat). Four variants: entry on the band or band + VWAP, long/short or long-only.

Fills: decision at T on the close of the M1 bar ending at T; filled at the open of the M1 bar at T (buy at ask,
sell at bid); 16:00 exit at the 16:00 M1 open. Costs: real Dukascopy bid/ask, $0 commission; stress 1 = 1.5x
the spread (around mid); stress 2 = real spread + 1.0 bp of mid per side. Gross = mid to mid.
1R = the previous 14 sessions' daily close-to-close std x entry mid (no hard stop: paper-faithful; live uses
it as a catastrophic stop). Sizing:
  fixed 0.5%   0.5% of equity per 1R (notional = 0.5% / daily std, about 0.3-0.5x equity)
  vol target   notional = equity x min(4, 2% / daily std) (paper; 4x is inside the 1:5-1:20 index leverage)
Both through the account sim (one position at a time, 2% daily cap, 3-loss tilt, 8% floor off).
Benchmarks: random-direction control (same times and costs, 2000 sign draws; p = share of draws whose mean
net R >= the strategy's) and long-only NY-session buy-and-hold (09:30 ask -> 16:00 bid, same sizing).
"""
import argparse
import dataclasses
from datetime import UTC, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

import screen_kit as sk
from backtest import DATA, load_config, load_m1, max_drawdown_pct, profit_factor, simulate_account
from monte_carlo import gate, simulate, trades_per_year
from msle.config import load_risk
from msle.features import trading_day_ids
from msle.strategies.noise_area import CLOSE, DECISIONS, NY, OPEN, Params, levels, positions, session_grid, trades
from walk_forward import OUT

YEARS = range(2020, 2025)
VARIANTS = {"band L/S": Params(), "band long-only": Params(long_only=True),
            "band+VWAP L/S": Params(vwap_entry=True), "band+VWAP long-only": Params(vwap_entry=True, long_only=True)}
COSTS = ("real", "1.5x spread", "+1bp/side")


def load(paths):
    m1 = load_m1(paths)
    assert m1["ts"].max() < datetime(2025, 1, 1, tzinfo=UTC), "2025+ must stay sealed"
    if m1["ask_c"].null_count():
        raise SystemExit(f"{m1['ask_c'].null_count():,} bid-only bars: this test needs the full BID+ASK download")
    return m1


def grids(m1):
    ts = m1["ts"].dt.epoch("s").to_numpy().astype(np.int64)
    col = {k: m1[k].to_numpy().astype(np.float64) for k in m1.columns if k != "ts"}
    mid = {x: (col[f"bid_{x}"] + col[f"ask_{x}"]) / 2 for x in "ohlc"}
    gm = session_grid({"ts": ts, **mid, "volume": col["volume"]})
    gb = session_grid({"ts": ts, **{x: col[f"bid_{x}"] for x in "ohlc"}, "volume": col["volume"]})
    ga = session_grid({"ts": ts, **{x: col[f"ask_{x}"] for x in "ohlc"}, "volume": col["volume"]})
    assert (gm["day"] == gb["day"]).all() and (gm["day"] == ga["day"]).all()

    def fill(g):                          # open of the bar at each column; a missing bar -> previous close
        return np.where(np.isfinite(g["o"]), g["o"], np.c_[g["o"][:, :1], g["c"][:, :-1]])
    return ts, col, gm, fill(gb), fill(ga)


def spread_profile(ts, col, gm):
    print("\n== 1. USATECHIDXUSD data and spread profile ==")
    loc = pd.to_datetime(ts, unit="s", utc=True).tz_convert(NY)
    minute = loc.hour * 60 + loc.minute
    rth = (minute >= OPEN) & (minute < CLOSE)
    sp = col["ask_c"] - col["bid_c"]
    bps = sp / col["bid_c"] * 1e4
    bad = ((col["bid_h"] < col["bid_l"]) | (col["ask_h"] < col["ask_l"]) | ~np.isfinite(sp) | (sp <= 0)
           | (col["bid_o"] > col["bid_h"]) | (col["bid_o"] < col["bid_l"]) | (col["bid_c"] > col["bid_h"])
           | (col["bid_c"] < col["bid_l"]))
    yr = loc.year.to_numpy()
    rows = []
    for y in YEARS:
        m, r = yr == y, (yr == y) & rth
        if not r.any():
            continue
        dd = [d for d in gm["date"] if d.year == y]
        rows.append({"year": y, "bars": int(m.sum()), "bad_ohlc_or_spread": int(bad[m].sum()),
                     "full_sessions": len(dd), "rth_spread_med_pts": np.median(sp[r]), "rth_spread_p90_pts":
                     np.percentile(sp[r], 90), "rth_spread_med_bps": np.median(bps[r]), "rth_spread_p90_bps":
                     np.percentile(bps[r], 90), "off_hours_med_pts": np.median(sp[m & ~rth]),
                     "rth_vol_med": np.median(col["volume"][r]), "zero_vol_rth_pct": (col["volume"][r] == 0).mean() * 100})
    print(pd.DataFrame(rows).to_string(index=False))
    n_rth = np.isfinite(gm["c"][:, :-1]).sum(1)
    print(f"  full sessions kept {len(gm['day'])} (NYSE holidays and 13:00 early closes dropped); RTH M1 bars per "
          f"session: median {np.median(n_rth):.0f}, min {n_rth.min()} of 390; 16:00 bar present "
          f"{np.isfinite(gm['o'][:, -1]).mean():.1%}")
    return rows


def trade_frame(gm, gb, ga, lv, tr):
    d, j0, j1, s = tr.T
    c_in = np.array(DECISIONS)[j0] - OPEN
    c_out = np.where(j1 < len(DECISIONS), np.array(DECISIONS + (CLOSE,))[j1] - OPEN, CLOSE - OPEN)
    bi, ai, bo, ao = gb[d, c_in], ga[d, c_in], gb[d, c_out], ga[d, c_out]
    open_ts = np.array([int(datetime.combine(gm["date"][k], time(9, 30), NY).timestamp()) for k in d], dtype=np.int64)
    return {"d": d, "s": s, "bi": bi, "ai": ai, "bo": bo, "ao": ao, "t_in": open_ts + c_in * 60,
            "t_out": open_ts + c_out * 60, "R": lv["vol"][d] * (bi + ai) / 2, "lev": lv["leverage"][d]}


def pnl(f, cost):
    """Per-trade price P&L (per unit) and entry mid."""
    mi, mo = (f["bi"] + f["ai"]) / 2, (f["bo"] + f["ao"]) / 2
    hi, ho = (f["ai"] - f["bi"]) / 2, (f["ao"] - f["bo"]) / 2
    k = {"gross": 0.0, "real": 1.0, "1.5x spread": 1.5, "+1bp/side": 1.0}[cost]
    extra = 1e-4 if cost == "+1bp/side" else 0.0
    ein = mi + f["s"] * (k * hi + extra * mi)
    eout = mo - f["s"] * (k * ho + extra * mo)
    return (eout - ein) * f["s"], mi


def account(f, px, mid, sizing, L):
    if sizing == "fixed 0.5%":
        r_acc = px / f["R"]
    else:
        r_acc = f["lev"] * px / mid / (L.risk_per_trade_pct / 100)
    taken, ret = simulate_account(f["t_in"], f["t_out"], trading_day_ids(f["t_in"]), r_acc, np.zeros(len(px)),
                                  np.full(len(px), np.nan), L, 1.0)
    return taken, np.asarray(ret)


def summary(name, sizing, f, L, promo, rng, control=True):
    out = {"strategy": name, "sizing": sizing}
    px_g, mid = pnl(f, "gross")
    r_g = px_g / f["R"]
    yr = f["t_in"].astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
    for cost in COSTS:
        px, _ = pnl(f, cost)
        r = px / f["R"]
        taken, ret = account(f, px, mid, sizing, L)
        tot = (np.prod(1 + ret) - 1) * 100
        if cost == "real":
            n = len(r)
            top = np.sort(ret)[::-1]
            out.update(trades=n, win=(r > 0).mean(), gross_R=r_g.mean(), gross_bps=(px_g / mid).mean() * 1e4,
                       net_R=r.mean(), net_bps=(px / mid).mean() * 1e4, t=r.mean() / (r.std(ddof=1) / np.sqrt(n)),
                       pf=profit_factor(r), total_pct=tot, mdd_pct=max_drawdown_pct(ret),
                       excl_top10_pct=(np.prod(1 + top[10:]) - 1) * 100,
                       pos_yrs=int(sum(r[yr == y].mean() > 0 for y in YEARS if (yr == y).any())))
            mc = simulate(ret, trades_per_year(f["t_in"][taken]), promo["mc_iterations"], promo["block_len"],
                          promo["ruin_pct"], promo["mc_seed"])
            ok, why = gate(mc, promo)
            out.update(mdd95=mc.get("mdd95_pct", np.nan), ror=mc.get("ror", np.nan), sharpe_p5=mc.get("sharpe_p5", np.nan), gate="PASS" if ok else
                       "fail: " + "; ".join(why))
            if control:
                cost_r = r_g - r
                move = r_g * f["s"]                             # direction-free mid move in R
                draws = rng.choice([-1.0, 1.0], size=(2000, n))
                cm = (draws * move - cost_r).mean(1)
                out.update(ctrl_R=cm.mean(), p_ctrl=(cm >= r.mean()).mean())
            years = {}
            for y in YEARS:
                m = (yr == y)[taken] if taken.any() else np.zeros(0, bool)
                years[y] = {"net_R": r[yr == y].mean(), "total_pct": (np.prod(1 + ret[m]) - 1) * 100,
                            "mdd_pct": max_drawdown_pct(ret[m]) if m.any() else np.nan, "trades": int((yr == y).sum())}
            out["_years"] = years
        else:
            out[f"net_R {cost}"] = r.mean()
            out[f"total_pct {cost}"] = tot
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    args = ap.parse_args()
    paths = args.data or [DATA / f"usatechidxusd_m1_{y}.parquet" for y in YEARS]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing {', '.join(p.name for p in missing)}: run research/dukascopy_ingest.py --symbol "
                         "USATECHIDXUSD --from 2020-01-01 --to 2024-12-31 (full BID+ASK)")
    m1 = load(paths)
    print(f"{m1.height:,} M1 bars {m1['ts'].min():%Y-%m-%d}..{m1['ts'].max():%Y-%m-%d}")
    ts, col, gm, gb, ga = grids(m1)
    spread_profile(ts, col, gm)
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    promo = load_config()["promotion"]
    rng = np.random.default_rng(7)
    rows = []
    lv = levels(gm, Params())
    for name, p in VARIANTS.items():
        tr = trades(positions(levels(gm, p), p))
        tr = tr[np.isfinite(lv["vol"][tr[:, 0]])]
        f = trade_frame(gm, gb, ga, lv, tr)
        px_r, _ = pnl(f, "real")
        px_g, _ = pnl(f, "gross")
        sk.export_trades(sk.slug("nas100_noise_area", name), f"noise area {name} (1R = daily std, no fixed stop)",
                         "USATECHIDXUSD", "nas100_noise_area", t_in=f["t_in"], t_out=f["t_out"], side=f["s"],
                         entry=np.where(f["s"] > 0, f["ai"], f["bi"]), stop=np.full(len(f["s"]), np.nan),
                         exit=np.where(f["s"] > 0, f["bo"], f["ao"]), r=px_r / f["R"], r_gross=px_g / f["R"], cost_r=(px_g - px_r) / f["R"],
                         R=f["R"], why=np.zeros(len(f["s"])))
        for sizing in ("fixed 0.5%", "vol target"):
            rows.append(summary(name, sizing, f, L, promo, rng))
    ok = np.flatnonzero(np.isfinite(lv["vol"]))
    bh = trade_frame(gm, gb, ga, lv, np.c_[ok, np.zeros(len(ok)), np.full(len(ok), len(DECISIONS)), np.ones(len(ok))]
                     .astype(np.int64))
    bh["t_in"] = bh["t_in"] - 30 * 60                                      # 09:30 open, not 10:00
    bh["bi"], bh["ai"] = gb[ok, 0], ga[ok, 0]
    bh["R"] = lv["vol"][ok] * (bh["bi"] + bh["ai"]) / 2
    for sizing in ("fixed 0.5%", "vol target"):
        rows.append(summary("buy&hold 09:30-16:00", sizing, bh, L, promo, rng, control=False))
    pd.set_option("display.width", 280, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_years"} for r in rows])
    print("\n== 2. Noise Area 2020-2024, pooled (real Dukascopy spread, $0 commission) ==")
    print(df.drop(columns=["gate"]).to_string(index=False))
    print(df[["strategy", "sizing", "gate"]].to_string(index=False))
    yrows = [{"strategy": r["strategy"], "sizing": r["sizing"], "year": y, **v} for r in rows for y, v in r["_years"].items()]
    ydf = pd.DataFrame(yrows)
    print("\n== 3. by year (real costs; total and MDD within the year) ==")
    print(ydf.pivot_table(index=["strategy", "sizing"], columns="year", values=["net_R", "total_pct", "mdd_pct"])
          .to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "nas100_noise_area.csv", index=False)
    ydf.to_csv(OUT / "nas100_noise_area_years.csv", index=False)
    print("wrote", OUT / "nas100_noise_area.csv")


if __name__ == "__main__":
    main()
