"""Track 1: zone-contact + Break-of-Structure retest screen on XAUUSD / EURUSD 2020-2024, rules only. Read-only.

    PYTHONPATH=python:research python research/bos_retest_screen.py [--controls 500]

2025-2026 are never read. Bid-only history: constant spread override. Costs: XAUUSD 0.25 spread + $5/lot (0.05/oz)
= 0.30/oz; EURUSD 0.15 pip + $5/lot (0.5 pip) = 0.65 pip. Stress: 1.5x spread and commission (all rows), EURUSD
also 1.2 pip all-in (0.7 spread + 0.5 commission).

umar_bos_retest (my calls marked *):
  levels    unmitigated swing zones on 15M and 1H bid bars: a swing high = high above the 2 bars before and
            after, known at the close of the 2nd bar after; supply zone = [max(open, close), high] of the swing
            bar, kept only if price closed below it when it became known (demand mirrors). Plus the prior
            trading day's high / low (17:00 NY days) as a one-price zone. A zone is mitigated by its first
            touch; only a first touch inside 08:00-11:00 New York, at most 5 days* after the zone formed, is a
            contact.
  trigger   on 1M or 5M bid bars from the contact bar: the structure level is the last swing low (2 bars each
            side) confirmed by the contact bar (swing high for longs). BOS = first close beyond it within 60 min*
            and before 11:00 NY; a close beyond the far side of the zone first cancels the setup.
  entry     Aggressive: market at the open after the BOS close. Conservative: limit at the broken level until
            11:00 NY.
  stop      beyond the extreme between contact and BOS + $0.50 (XAU) / 1 pip (EUR). Planned stops below the floor
            are skipped: XAU $6.00; EUR 24 pip (report) or 13 pip (5% cost floor).
  exit      2R target; variant: stop to the entry price once a closed M1 bar reaches +1R. Flat 16:00 New York.
  per day   at most 2 trades, none after the first loss, one position at a time; duplicate setups (same BOS
            bar and side from several zones) are counted once.

xau_asian_drift_catastrophe: long XAUUSD at 00:00 / 01:00 UTC, exit 06:30 UTC, stop 3x ATR(14, 15M) (as before) or
a 5% catastrophe stop; compare in bps (R units differ by stop).

Every row: net and gross EV, t, one-sided p, Benjamini-Hochberg q over all rows of this run (the honest variant
count), PF, continuous MDD at 0.5% risk (8% floor off), positive years, 1.5x (and 1.2 pip) cost EV, the result
without the 10 best trades, a random-direction control (same entries, stops and targets, market entries,
`--controls` sign draws; p = share with mean net R >= the row's), and buy-and-hold of the symbol.
"""
import argparse
import dataclasses
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import t as tdist

from backtest import DATA, load_m1, max_drawdown_pct, profit_factor, simulate_account, to_bars
from msle.config import load_risk
from msle.features import NY, atr, daily_context, trading_day_ids
from msle.strategies.displacement import _local
from report_strategies_screen import DAYS, at, last_closed, px_at
from walk_forward import OUT, apply_spread_override

YEARS = range(2020, 2025)
COST = {"XAUUSD": (0.25, 0.05), "EURUSD": (0.15e-4, 0.5e-4)}          # (spread, commission per unit)
STRESS = {"XAUUSD": {"1.5x": (0.375, 0.075)}, "EURUSD": {"1.5x": (0.225e-4, 0.75e-4), "1.2pip": (0.7e-4, 0.5e-4)}}
BUF = {"XAUUSD": 0.50, "EURUSD": 1e-4}
FLOORS = {"XAUUSD": ((6.0, "$6"),), "EURUSD": ((24e-4, "24pip"), (13e-4, "13pip"))}
UNIT = {"XAUUSD": (1.0, "$"), "EURUSD": (1e4, "pip")}
WIN0, WIN1, FLAT = 8 * 60, 11 * 60, 16 * 60
MAX_AGE_S = 5 * 86400
BOS_WINDOW_S = 60 * 60


@njit(cache=True)
def resolve(t, side, stop, tgt_r, be_r, deadline, limit, fill_by, ts, bo, bh, bl, spread):
    """Absolute stop; target / breakeven trigger in R from the reference (fill, or the limit price).
    Returns entry, exit, R (|ref - stop|), t_in, t_out, reason (1 stop, 2 target, 0 time, 3 breakeven stop)."""
    n, m = len(t), len(ts)
    e_px, x_px, rr = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    t_in, t_out, why = np.zeros(n, np.int64), np.zeros(n, np.int64), np.full(n, -1, np.int8)
    for k in range(n):
        s = side[k]
        j = np.searchsorted(ts, t[k])
        if j >= m:
            continue
        if np.isnan(limit[k]):
            if ts[j] - t[k] > 900:
                continue
            e = bo[j] + spread if s > 0 else bo[j]
            ref = e
        else:
            ref, e = limit[k], np.nan
            while j < m and ts[j] < fill_by[k]:
                if s > 0 and bl[j] + spread <= ref:
                    e = min(ref, bo[j] + spread)
                    break
                if s < 0 and bh[j] >= ref:
                    e = max(ref, bo[j])
                    break
                j += 1
            if np.isnan(e) or j >= m:
                continue
        if ts[j] >= deadline[k]:
            continue
        r = (ref - stop[k]) * s
        if r <= 0:
            continue
        st, tgt, trig = stop[k], ref + s * tgt_r[k] * r, ref + s * be_r[k] * r
        first, x, tx, w, moved = j, np.nan, 0, -1, False
        while j < m:
            if ts[j] >= deadline[k]:
                x, tx, w = (bo[j] if s > 0 else bo[j] + spread), ts[j], 0
                break
            if s > 0:
                if bl[j] <= st:
                    x, w = min(st, bo[j]), 3 if moved else 1
                elif tgt_r[k] > 0 and j > first and bh[j] >= tgt:
                    x, w = tgt, 2
            else:
                if bh[j] + spread >= st:
                    x, w = max(st, bo[j] + spread), 3 if moved else 1
                elif tgt_r[k] > 0 and j > first and bl[j] + spread <= tgt:
                    x, w = tgt, 2
            if w >= 0:
                tx = ts[j] + 60
                break
            if be_r[k] > 0 and not moved and ((s > 0 and bh[j] >= trig) or (s < 0 and bl[j] + spread <= trig)):
                st, moved = e, True
            j += 1
        if w < 0:
            continue
        e_px[k], x_px[k], rr[k], t_in[k], t_out[k], why[k] = e, x, r, ts[first], tx, w
    return e_px, x_px, rr, t_in, t_out, why


@njit(cache=True)
def first_touch(conf_ts, lo, hi, supply, ts, h, l, max_s):
    """M1 index of the first touch of each zone after it is known, or -1 (none within max_s)."""
    out = np.full(len(conf_ts), -1, np.int64)
    for k in range(len(conf_ts)):
        j = np.searchsorted(ts, conf_ts[k])
        while j < len(ts) and ts[j] - conf_ts[k] <= max_s:
            if (supply[k] and h[j] >= lo[k]) or (not supply[k] and l[j] <= hi[k]):
                out[k] = j
                break
            j += 1
    return out


def swings(h, l, n=2):
    """Boolean swing highs / lows: strictly beyond the n bars on each side."""
    hi, lo = np.ones(len(h), bool), np.ones(len(l), bool)
    for k in range(1, n + 1):
        hi &= (h > np.r_[np.full(k, np.inf), h[:-k]]) & (h > np.r_[h[k:], np.full(k, np.inf)])
        lo &= (l < np.r_[np.full(k, -np.inf), l[:-k]]) & (l < np.r_[l[k:], np.full(k, -np.inf)])
    return hi, lo


def zones(b, tf):
    """(known_ts, lo, hi, supply) of the 15M / 1H swing zones."""
    o, h, l, c = b["o"], b["h"], b["l"], b["c"]
    sh, sl = swings(h, l)
    i = np.arange(len(c) - 2)
    out = []
    for mask, supply in ((sh[:-2], True), (sl[:-2], False)):
        k = i[mask]
        lo = np.maximum(o[k], c[k]) if supply else l[k]
        hi = h[k] if supply else np.minimum(o[k], c[k])
        ok = (c[k + 2] < lo) if supply else (c[k + 2] > hi)
        out.append((b["ts"][k + 2][ok] + tf * 60, lo[ok], hi[ok], np.full(ok.sum(), supply)))
    return tuple(np.concatenate(x) for x in zip(*out))


def contacts(m1b, b15, b60):
    """Contacts inside 08:00-11:00 New York: (M1 index, zone lo, zone hi, supply)."""
    ts, h, l = m1b["ts"], m1b["h"], m1b["l"]
    parts = [zones(b15, 15), zones(b60, 60)]
    ctx = daily_context(ts, h, l, m1b["c"])
    start = np.r_[0, np.flatnonzero(np.diff(ctx["day"])) + 1]           # first M1 bar of each trading day
    for supply, lvl in ((True, ctx["prev_h"][start]), (False, ctx["prev_l"][start])):
        ok = np.isfinite(lvl)
        parts.append((ts[start][ok], lvl[ok], lvl[ok], np.full(ok.sum(), supply)))
    kt, lo, hi, sup = (np.concatenate(x) for x in zip(*parts))
    j = first_touch(kt, lo, hi, sup, ts, h, l, MAX_AGE_S)
    _, minute = _local(ts, NY)
    wd = ((ts // 86400) + 3) % 7 < 5
    ok = (j >= 0)
    ok[ok] &= (minute[j[ok]] >= WIN0) & (minute[j[ok]] < WIN1) & wd[j[ok]]
    pd_mask = np.r_[np.zeros(len(parts[0][0]) + len(parts[1][0]), bool), np.ones(len(kt) - len(parts[0][0]) - len(parts[1][0]), bool)]
    same_day = ~pd_mask | (j < 0) | (trading_day_ids(ts[np.maximum(j, 0)]) == trading_day_ids(kt))
    ok &= same_day                                                     # prior-day levels: that day only
    order = np.argsort(j[ok], kind="stable")
    return j[ok][order], lo[ok][order], hi[ok][order], sup[ok][order]


def setups(m1b, bb, tf, cont, buf):
    """BOS setups: (signal ts, side, stop, BOS close, broken level) per unique (BOS bar, side)."""
    ts, o, h, l, c = bb["ts"], bb["o"], bb["h"], bb["l"], bb["c"]
    sh, sl = swings(h, l)
    conf_hi = np.flatnonzero(sh) + 2                                   # bar whose close confirms the swing
    conf_lo = np.flatnonzero(sl) + 2
    _, minute = _local(ts + tf * 60, NY)
    seen, out = set(), []
    for jm, zlo, zhi, sup in zip(*cont):
        kc = np.searchsorted(ts, m1b["ts"][jm], side="right") - 1
        conf = conf_lo if sup else conf_hi
        p = np.searchsorted(conf, kc, side="right") - 1
        if p < 0:
            continue
        lvl = l[conf[p] - 2] if sup else h[conf[p] - 2]
        ext = -np.inf if sup else np.inf
        t_end = m1b["ts"][jm] + BOS_WINDOW_S
        for k in range(kc, len(ts)):
            if ts[k] + tf * 60 > t_end or minute[k] > WIN1 or (minute[k] < WIN0 and k > kc):
                break
            ext = max(ext, h[k]) if sup else min(ext, l[k])
            if (sup and c[k] > zhi) or (not sup and c[k] < zlo):
                break
            if (sup and c[k] < lvl) or (not sup and c[k] > lvl):
                key = (k, sup)
                if key not in seen:
                    seen.add(key)
                    s = -1 if sup else 1
                    out.append((ts[k] + tf * 60, s, ext + buf if sup else ext - buf, c[k], lvl))
                break
    return np.array(out, dtype=np.float64).reshape(-1, 5)


def fill_by_11(t_sig) -> np.ndarray:
    d = np.array([datetime.fromtimestamp(int(x), UTC).astimezone(NY).date() for x in t_sig], dtype="datetime64[D]")
    return at(d, WIN1, NY), at(d, FLAT, NY)


def daily_rules(t_in, t_out, r, day):
    """At most 2 per trading day, none after the first loss, one at a time."""
    keep = np.zeros(len(r), bool)
    cnt, lost, cur, busy = 0, False, None, -1
    for i in np.argsort(t_in, kind="stable"):
        if day[i] != cur:
            cur, cnt, lost = day[i], 0, False
        if cnt >= 2 or lost or t_in[i] < busy:
            continue
        keep[i], cnt, busy = True, cnt + 1, t_out[i]
        lost = r[i] < 0
    return keep


def run(tr, A, cost, rules=True):
    spread, comm = cost
    e, x, rr, t_in, t_out, why = resolve(tr["t"], tr["side"], tr["stop"], tr["tgt_r"], tr["be_r"], tr["deadline"],
                                         tr["limit"], tr["fill_by"], A["ts"], A["bo"], A["bh"], A["bl"], spread)
    ok = np.isfinite(e)
    r = (x - e) * tr["side"] / rr - comm / rr
    bps = (x - e) * tr["side"] / e * 1e4
    keep = ok.copy()
    if rules:
        idx = np.flatnonzero(ok)
        keep[idx] = daily_rules(t_in[idx], t_out[idx], r[idx], trading_day_ids(t_in[idx]))
    return {"keep": keep, "r": r[keep], "bps": bps[keep], "R": rr[keep], "t_in": t_in[keep], "t_out": t_out[keep],
            "comm_r": (comm / rr)[keep], "side": tr["side"][keep], "why": why[keep]}


def year_of(ts):
    return np.asarray(ts).astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970


def evaluate(name, sym, tr, A, L, rng, n_ctrl, bh_pct):
    g, b = run(tr, A, (0.0, 0.0)), run(tr, A, COST[sym])
    r, n = b["r"], len(b["r"])
    row = {"row": name, "trades": n}
    if n < 3:
        return row
    taken, ret = simulate_account(b["t_in"], b["t_out"], trading_day_ids(b["t_in"]), r, b["comm_r"],
                                  np.full(n, np.nan), L, 1.0)
    t = r.mean() / (r.std(ddof=1) / np.sqrt(n))
    yr = year_of(b["t_in"])
    top = np.sort(ret)[::-1]
    row.update(win=(r > 0).mean(), gross_R=g["r"].mean(), net_R=r.mean(), net_bps=b["bps"].mean(), t=t,
               p=1 - tdist.cdf(t, n - 1), pf=profit_factor(r), mdd_pct=max_drawdown_pct(ret),
               total_pct=(np.prod(1 + ret) - 1) * 100, excl_top10_pct=(np.prod(1 + top[10:]) - 1) * 100,
               pos_yrs=int(sum(r[yr == y].mean() > 0 for y in YEARS if (yr == y).any())),
               tgt_hit=(b["why"] == 2).mean(), avg_stop=np.mean(b["R"]) * UNIT[sym][0])
    for k, c in STRESS[sym].items():
        row[f"net_R {k}"] = run(tr, A, c)["r"].mean()
    # random direction: same entry time, R, target and breakeven, market entries, both sides resolved once
    sel = np.flatnonzero(b["keep"])
    both = []
    for s in (1, -1):
        c = {k: v[sel].copy() for k, v in tr.items()}
        c["t"], c["limit"] = b["t_in"], np.full(n, np.nan)
        c["side"] = np.full(n, s, np.int64)
        px = px_at({"ts": A["ts"], "bid_o": A["bo"]}, b["t_in"]) + (COST[sym][0] if s > 0 else 0.0)
        c["stop"] = px - s * b["R"]
        res = run(c, A, COST[sym], rules=False)
        full = np.full(n, np.nan)
        full[res["keep"]] = res["r"]
        both.append(full)
    both = np.vstack(both)
    okc = np.isfinite(both).all(0)
    pick = rng.integers(0, 2, size=(n_ctrl, okc.sum()))
    cm = np.where(pick == 0, both[0, okc], both[1, okc]).mean(1)
    row.update(ctrl_R=cm.mean(), p_ctrl=(cm >= r.mean()).mean(), bh_pct=bh_pct)
    for y in YEARS:
        row[f"ev_{y}"] = r[yr == y].mean() if (yr == y).any() else np.nan
    return row


def build(t, side, stop, deadline, tgt_r=0.0, be_r=0.0, limit=np.nan, fill_by=0):
    n = len(t)
    f = lambda v, dt: np.broadcast_to(np.asarray(v, dtype=dt), (n,)).copy()   # noqa: E731
    return {"t": f(t, np.int64), "side": f(side, np.int64), "stop": f(stop, np.float64),
            "deadline": f(deadline, np.int64), "tgt_r": f(tgt_r, np.float64), "be_r": f(be_r, np.float64),
            "limit": f(limit, np.float64), "fill_by": f(fill_by, np.int64)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controls", type=int, default=500)
    args = ap.parse_args()
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    rng = np.random.default_rng(7)
    rows, dist = [], []
    for sym in ("XAUUSD", "EURUSD"):
        m1 = load_m1([DATA / f"{sym.lower()}_m1_{y}.parquet" for y in YEARS])
        assert m1["ts"].max() < datetime(2025, 1, 1, tzinfo=UTC), "2025+ must stay sealed"
        m1 = apply_spread_override(m1, 0.0)
        A = {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64),
             **{f"b{x}": m1[f"bid_{x}"].to_numpy().astype(np.float64) for x in "ohlc"}}
        m1b = {"ts": A["ts"], "o": A["bo"], "h": A["bh"], "l": A["bl"], "c": A["bc"]}
        bh_pct = (A["bo"][-1] / A["bo"][0] - 1) * 100
        cont = contacts(m1b, to_bars(m1, 15), to_bars(m1, 60))
        print(f"{sym}: {len(cont[0])} zone contacts in 08:00-11:00 NY ({cont[3].sum()} supply)", flush=True)
        mult, unit = UNIT[sym]
        for tf in (1, 5):
            bb = m1b if tf == 1 else to_bars(m1, 5)
            st = setups(m1b, bb, tf, cont, BUF[sym])
            t_sig, side, stop, c_bos, lvl = st.T
            fb, dl = fill_by_11(t_sig)
            for entry in ("aggressive", "conservative"):
                ref = c_bos if entry == "aggressive" else lvl
                d = np.abs(ref - stop) * mult
                dist.append({"symbol": sym, "bos_tf": f"{tf}m", "entry": entry, "setups": len(d),
                             **{f"p{q}": np.percentile(d, q) for q in (10, 25, 50, 75, 90)},
                             **{f">= {lab}": int((d >= fl * mult).sum()) for fl, lab in FLOORS[sym]}, "unit": unit})
                for fl, lab in FLOORS[sym]:
                    keep = np.abs(ref - stop) >= fl
                    for be in (0.0, 1.0):
                        tr = build(t_sig[keep], side[keep], stop[keep], dl[keep], 2.0, be,
                                   np.nan if entry == "aggressive" else lvl[keep], fb[keep])
                        name = f"{sym} bos {tf}m {entry[:4]} floor {lab} 2R" + (" BE@1R" if be else "")
                        rows.append(evaluate(name, sym, tr, A, L, rng, args.controls, bh_pct))
                        print(f"  {name:44s} n {rows[-1]['trades']:4d}  net {rows[-1].get('net_R', np.nan):+.3f}R  "
                              f"t {rows[-1].get('t', np.nan):+.2f}", flush=True)
        if sym == "XAUUSD":
            b15 = to_bars(m1, 15)
            a15 = atr(b15["h"], b15["l"], b15["c"])
            for hour in (0, 1):
                t = at(DAYS, hour * 60, UTC)
                px = px_at({"ts": A["ts"], "bid_o": A["bo"]}, t)
                i = last_closed(b15, 15, t)
                for lab, dist_px in (("3xATR15", 3 * a15[np.maximum(i, 0)]), ("5% catastrophe", 0.05 * px)):
                    ok = np.isfinite(px) & np.isfinite(dist_px) & (i >= 0)
                    tr = build(t[ok], 1, px[ok] + COST[sym][0] - dist_px[ok], at(DAYS, 390, UTC)[ok])
                    name = f"XAUUSD asian_drift {hour:02d}:00 UTC stop {lab}"
                    rows.append(evaluate(name, sym, tr, A, L, rng, args.controls, bh_pct))
                    print(f"  {name:44s} n {rows[-1]['trades']:4d}  net {rows[-1]['net_bps']:+.2f} bps  "
                          f"t {rows[-1]['t']:+.2f}", flush=True)
    df = pd.DataFrame(rows)
    ok = df["p"].notna()
    p = df.loc[ok, "p"].to_numpy()
    order = np.argsort(p)
    q = np.empty(len(p))
    q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    df.loc[ok, "q_BH"] = np.minimum(q, 1.0)
    pd.set_option("display.width", 300, "display.max_columns", 40, "display.max_rows", 200,
                  "display.float_format", "{:.3f}".format)
    print("\n== stop-size distribution of BOS setups (planned stop, before the floor) ==")
    print(pd.DataFrame(dist).to_string(index=False))
    cols = ["row", "trades", "win", "gross_R", "net_R", "net_bps", "t", "p", "q_BH", "pf", "mdd_pct", "pos_yrs",
            "net_R 1.5x", "net_R 1.2pip", "total_pct", "excl_top10_pct", "ctrl_R", "p_ctrl", "tgt_hit", "avg_stop",
            "bh_pct"]
    print(f"\n== Track 1 results, 2020-2024 ({ok.sum()} rows tested; q_BH = Benjamini-Hochberg over all of them) ==")
    print(df[[c for c in cols if c in df]].to_string(index=False))
    print("\n== net EV by year ==")
    print(df[["row", *[f"ev_{y}" for y in YEARS]]].to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "bos_retest_screen.csv", index=False)
    pd.DataFrame(dist).to_csv(OUT / "bos_retest_stops.csv", index=False)


if __name__ == "__main__":
    main()
