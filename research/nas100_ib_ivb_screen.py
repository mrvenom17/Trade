"""Track 2: NY opening-range (IVB) and Initial-Balance (IB25, IB breakout) screens on USATECHIDXUSD 2020-2024.

    PYTHONPATH=python:research python research/nas100_ib_ivb_screen.py [--data ...] [--controls 500]

Reads research/data/usatechidxusd_m1_2020..2024.parquet (full BID+ASK; bid-only and 2025+ refused). Real
Dukascopy bid/ask, $0 commission; stress: 1.5x the spread around mid; gross: mid fills. Only full NYSE sessions
(holidays and 13:00 half-days dropped; msle.strategies.noise_area.session_grid). Signals on mid prices.
Every row: max 1 trade a day, no entries after 13:30 ET, flat 15:55 ET.

fabio_ivb   opening range = 09:30-10:00 ET high / low; days whose range > 2x the median of the previous 20
            sessions' ranges are skipped.
  A         long only: buy stop 0.1 point above the range high from 10:00 (no order-flow proxy: it needs the
            breakout bar's close, which is version B).
  B         both sides: the first 5M close outside the range (from the 10:00-10:05 bar) -> market at the next open;
            proxy variant: that bar's volume > 1.5x the mean of the previous 20 session 5M bars and its body >= 50%
            of its range, else no trade that day.
  stops     the opposite side of the range or its midpoint; targets 1R / 2R from the order (A) or signal close (B).
dan_ib25    IB = 09:30-10:30 ET. F = the extreme made first, S = the one made second (same bar: skipped).
            Limit at IB25 (25% of the IB from S toward F) in the direction of S, stop IB50, target S (1:1), live
            10:30-13:30; skipped when the 10:30 session VWAP lies between entry and target (variant: no filter),
            and when the 10:30 price is no longer between IB25 and S* (the pullback already happened: a resting
            limit would fill at once, often beyond the stop).
ib_x1       plain IB breakout: the first 5M close outside the IB after 10:30 -> market at the next open; stop the
            opposite IB side or IB50; exit 15:55 or a 1R target.
Each row also gets the random-direction control (`--controls` draws), the NY-session buy-and-hold
(09:30 ask -> 16:00 bid, every full session), Benjamini-Hochberg q over all rows and the result without the 10 best.
"""
import argparse
import dataclasses
from datetime import datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

import screen_kit as sk
from backtest import DATA
from msle.config import load_risk
from msle.strategies.noise_area import NY, session_grid
from walk_forward import OUT

YEARS = range(2020, 2025)
TICK = 0.1
CUTOFF, FLAT = 13 * 60 + 30, 15 * 60 + 55


def range_ok(rng, k=2.0, n=20) -> np.ndarray:
    """Range <= k x the median of the previous n ranges (False until n exist)."""
    med = pd.Series(rng).rolling(n).median().shift(1).to_numpy()
    return np.isfinite(med) & (rng <= k * med)


def bars5(g) -> dict:
    """Session-only 5M mid bars per day: (days x 78) o, h, l, c, v."""
    D = g["c"].shape[0]
    sh = (D, 78, 5)
    o, h, l, c, v = (g[k][:, :390].reshape(sh) for k in "ohlcv")
    return {"o": o[:, :, 0], "h": np.nanmax(h, 2), "l": np.nanmin(l, 2), "c": c[:, :, -1], "v": np.nansum(v, 2)}


def proxy(b5, k=1.5, n=20) -> np.ndarray:
    """Volume > k x the previous n session bars' mean and body >= 50% of range (days x 78)."""
    v = b5["v"].ravel()
    prev = pd.Series(v).rolling(n).mean().shift(1).to_numpy().reshape(b5["v"].shape)
    body = np.abs(b5["c"] - b5["o"]) >= 0.5 * (b5["h"] - b5["l"])
    return (b5["v"] > k * prev) & body


def first_close_outside(c, hi, lo, k0, k1) -> tuple[np.ndarray, np.ndarray]:
    """Per day: first 5M bar index in [k0, k1] closing above hi (+1) / below lo (-1); (-1, 0) if none."""
    out_k, out_s = np.full(len(c), -1), np.zeros(len(c), np.int64)
    for d in range(len(c)):
        for k in range(k0, k1 + 1):
            if c[d, k] > hi[d] or c[d, k] < lo[d]:
                out_k[d], out_s[d] = k, 1 if c[d, k] > hi[d] else -1
                break
    return out_k, out_s


def ib_setup(h, l) -> dict:
    """IB25 setup per day from IB bar highs / lows (days x 60). side = direction of S (0: same bar)."""
    hi, lo = h.max(1), l.min(1)
    t_hi, t_lo = h.argmax(1), l.argmin(1)
    side = np.where(t_hi > t_lo, 1, np.where(t_lo > t_hi, -1, 0))
    rng = hi - lo
    s_px = np.where(side > 0, hi, lo)
    return {"side": side, "hi": hi, "lo": lo, "mid": (hi + lo) / 2, "target": s_px,
            "entry": s_px - side * 0.25 * rng}


def session_vwap(g, upto) -> np.ndarray:
    tp = (g["h"][:, :upto] + g["l"][:, :upto] + g["c"][:, :upto]) / 3
    v = np.nan_to_num(g["v"][:, :upto])
    return np.where(v.sum(1) > 0, (tp * v).sum(1) / np.maximum(v.sum(1), 1e-12), tp.mean(1))


def build_rows(g, open_ts) -> list[tuple[str, dict]]:
    rows = []
    day_min = lambda m: open_ts + (m - 570) * 60                                 # noqa: E731
    cut, flat = day_min(CUTOFF), day_min(FLAT)
    b5 = bars5(g)
    px = proxy(b5)
    # fabio_ivb
    hi, lo = g["h"][:, :30].max(1), g["l"][:, :30].min(1)
    ok = range_ok(hi - lo)
    mid = (hi + lo) / 2
    for slab, stop in (("opp", lo), ("mid", mid)):
        for tr_ in (1.0, 2.0):
            p = hi + TICK
            tg = p + tr_ * (p - stop)
            d = np.flatnonzero(ok)
            rows.append((f"ivb A long buy-stop, stop {slab}, {tr_:g}R",
                         sk.trades(day_min(600)[d], 1, stop[d], tg[d], flat[d], p[d], sk.STOP, cut[d])))
    k, s = first_close_outside(b5["c"], hi, lo, 6, (CUTOFF - 570) // 5 - 1)
    for use_proxy in (False, True):
        sel = ok & (k >= 0)
        if use_proxy:
            sel &= px[np.arange(len(k)), np.maximum(k, 0)]
        d = np.flatnonzero(sel)
        kk, ss = k[d], s[d]
        ref = b5["c"][d, kk]
        for slab, stop in (("opp", np.where(ss > 0, lo[d], hi[d])), ("mid", mid[d])):
            for tr_ in (1.0, 2.0):
                tg = ref + ss * tr_ * np.abs(ref - stop)
                rows.append((f"ivb B 5m close{' +proxy' if use_proxy else ''}, stop {slab}, {tr_:g}R",
                             sk.trades(open_ts[d] + (kk + 1) * 300, ss, stop, tg, flat[d])))
    # dan_ib25
    ib = ib_setup(g["h"][:, :60], g["l"][:, :60])
    vw = session_vwap(g, 60)
    between = (vw - ib["entry"]) * (vw - ib["target"]) < 0
    live = (g["c"][:, 59] - ib["entry"]) * (g["c"][:, 59] - ib["target"]) < 0     # 10:30 price still between
    for filt in (True, False):
        d = np.flatnonzero((ib["side"] != 0) & live & (~between if filt else True))
        rows.append((f"ib25 limit, stop IB50, 1:1{', VWAP filter' if filt else ''}",
                     sk.trades(day_min(630)[d], ib["side"][d], ib["mid"][d], ib["target"][d], flat[d],
                               ib["entry"][d], sk.LIMIT, cut[d])))
    # ib_x1 baseline
    k, s = first_close_outside(b5["c"], ib["hi"], ib["lo"], 12, (CUTOFF - 570) // 5 - 1)
    d = np.flatnonzero(k >= 0)
    kk, ss = k[d], s[d]
    ref = b5["c"][d, kk]
    for slab, stop in (("opp", np.where(ss > 0, ib["lo"][d], ib["hi"][d])), ("IB50", ib["mid"][d])):
        for tlab in ("15:55", "1R"):
            tg = np.nan if tlab == "15:55" else ref + ss * np.abs(ref - stop)
            rows.append((f"ib_x1 5m close, stop {slab}, exit {tlab}",
                         sk.trades(open_ts[d] + (kk + 1) * 300, ss, stop, tg, flat[d])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    ap.add_argument("--controls", type=int, default=500)
    args = ap.parse_args()
    paths = args.data or [DATA / f"usatechidxusd_m1_{y}.parquet" for y in YEARS]
    if missing := [p.name for p in paths if not p.exists()]:
        raise SystemExit(f"missing {', '.join(missing)}: finish the USATECHIDXUSD BID+ASK download first")
    a = sk.load_bid_ask(paths)
    mid = {x: (a[f"bid_{x}"] + a[f"ask_{x}"]) / 2 for x in "ohlc"}
    g = session_grid({"ts": a["ts"], **mid, "volume": a["volume"]})
    open_ts = np.array([int(datetime.combine(d, time(9, 30), NY).timestamp()) for d in g["date"]], dtype=np.int64)
    print(f"{len(a['ts']):,} M1 bars; {len(g['date'])} full NYSE sessions {g['date'][0]}..{g['date'][-1]}")
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    rng = np.random.default_rng(7)
    gross, wide = sk.mid_only(a), sk.widen(a, 1.5)
    bh = sk.run(sk.trades(open_ts, 1, deadline=open_ts + 390 * 60, r_unit=1.0), a)
    bh_pct = (np.prod(1 + bh["bps"] / 1e4) - 1) * 100
    out = []
    for name, tr in build_rows(g, open_ts):
        res = sk.run(tr, a)
        row = {"row": name, **sk.metrics(res, L, YEARS)}
        sk.export_res(sk.slug("nas100_ib_ivb", name), name, "USATECHIDXUSD", "nas100_ib_ivb_screen", tr, a)
        if row["trades"] >= 3:
            row["gross_R"] = sk.run(tr, gross)["r"].mean()
            row["net_R 1.5x"] = sk.run(tr, wide)["r"].mean()
            row["ctrl_R"], row["p_ctrl"] = sk.random_direction(res, tr, a, 0.0, rng, args.controls)
            row["avg_R_pts"] = res["R"].mean()
        row["session_bh_pct"] = bh_pct
        out.append(row)
        print(f"  {name:48s} n {row['trades']:4d}  net {row.get('net_R', np.nan):+.3f}R  t {row.get('t', np.nan):+.2f}",
              flush=True)
    df = pd.DataFrame(out)
    ok = df["p"].notna()
    df.loc[ok, "q_BH"] = sk.bh_q(df.loc[ok, "p"])
    pd.set_option("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    cols = ["row", "trades", "win", "gross_R", "net_R", "net_bps", "t", "p", "q_BH", "pf", "mdd_pct", "pos_yrs",
            "net_R 1.5x", "total_pct", "excl_top10_pct", "ctrl_R", "p_ctrl", "tgt_hit", "stop_hit", "avg_R_pts",
            "session_bh_pct"]
    print(f"\n== Track 2, 2020-2024 ({ok.sum()} rows; q_BH over all) ==")
    print(df[[c for c in cols if c in df]].to_string(index=False))
    print(df[["row", *[f"ev_{y}" for y in YEARS]]].to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "nas100_ib_ivb_screen.csv", index=False)


if __name__ == "__main__":
    main()
