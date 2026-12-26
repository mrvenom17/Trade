"""Rules-only screen of the report strategies on 2020-2024 (2025-2026 stay sealed), then ML on survivors.

    python research/report_strategies_screen.py [--controls 20] [--no-ml]

Reads only research/data/{xauusd,eurusd}_m1_2020..2024.parquet (bid-only; constant spread override).
Costs: XAUUSD 0.25 spread + $7/lot (100 oz); EURUSD 0.15 pip + $5/lot (100k) = 0.65 pip. Every row is also
run at zero cost (gross) and at 1.5x spread and commission (stress).

Execution (M1, shared by every row): market entry at the first M1 open at/after the signal time (ask for
buys, bid for sells; skipped if that bar is > 15 min late, e.g. holidays); limit entries fill when the bid
(sells) / ask (buys) trades through the limit before fill_by. Stop checked from the entry bar, target
from the next bar, stop first when both are hit inside one bar; gaps fill at the open. Deadline exit at the
open of the first M1 bar at/after the deadline. 1R = stop distance; net R includes spread and commission.

Rules (my calls where the brief left a detail open are marked *):
  xau_asian_drift    long at 00:00 or 01:00 UTC, stop 3x ATR(14) of 15M bars, exit 06:30 UTC; filter: prior
                     trading-day close (17:00 NY days) > SMA50 of trading-day closes.
  xau_orb_rsi        opening range = the first 30M bar (08:00 London = LD-B; 00:00 UTC = AS-B). First 30M
                     close beyond it within the next 4h* with RSI(14, 30M) > 50 long / < 50 short*; stop the
                     opposite side of the range*; exit 7h after entry.
  xau_asian_brk_4h   Asian range 00:00-07:00 UTC; first 15M close crossing it between 07:00 and 10:00 UTC in
                     the 4H trend direction (last closed 4H close vs EMA50 of 4H closes); stop 2x 1H ATR;
                     exit 16:50 New York.
  xau_comex_last30   ret = price 13:00 ET / price 13:30 ET of the prior trading day - 1; trade its sign at
                     13:00 ET, exit 13:30 ET; stop 2x 1H ATR*. Filter: |ret| > 0.5 x std of the prior 60 rets.
  eur_pre_ecb_fix    short 08:00 London, 15-pip stop, exit 13:15 London; last trading day of each month skipped.
  eur_london_fix_w   leg A short 13:15-16:00 London; leg B long 16:00 London - 17:00 New York; leg B' long
                     16:00-17:00 London; 15-pip stop.
  eur_monthend_fix   last trading day of each month: fade the 15:00-16:00 London move from 16:00 London to
                     17:00 New York, 15-pip stop.
  eur_asian_sweep_fvg  Asian range 00:00-07:00 London (15M). In 07:00-10:00 London, the first bar beyond it is
                     the sweep (days sweeping both sides in one bar are skipped); then the first 15M FVG against
                     it (bars k-2, k at/after the sweep: high[k] < low[k-2] after a high sweep) whose close is
                     back inside the range. Limit at the gap's near edge until 10:00 London, stop at the sweep
                     extreme, target 1.5R / 2.0R, else exit 16:50 New York*.

Random control (per row): for every trade, `--controls` draws of a random M1 time in the same calendar
year and a random direction, with the same hold length, the same stop as a fraction of price, the same
target R and the same costs (market entry). Draws whose deadline is not followed by a bar within 1h
(weekends) are redrawn. beat_yrs = years where the row's net EV beats its control's net EV.
Survivor rule: (net EV >= 0, or net EV >= -0.01R with gross EV >= 1.5x cost) and beat_yrs >= 3.

Step 2 (survivors only): FEATURES + CONTEXT on 15M bars at the last bar closed by the signal (spread_atr
excluded), y = net R > 0, logreg L2-CV + Platt and lightgbm, 24/36-month rolling windows, 1-month test,
24h purge + embargo; take p > break-even win rate al / (aw + al) from each fold's training trades; one
continuous account (0.5%, daily cap, tilt, floor off) and the 10,000-path Monte Carlo gate.
Many rows are compared: expect multiple-testing false positives; nothing here is out-of-sample.
"""
import argparse
import dataclasses
import warnings
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from numba import njit

from backtest import DATA, load_config, load_m1, max_drawdown_pct, profit_factor, simulate_account, to_bars, windows
from ml_stage2 import MODELS, metrics, run_wfo
from msle.config import load_risk
from msle.features import NY, atr, bar_features, hourly_atr, trading_day_ids, vectors
from msle.strategies.displacement import _local
from runner_screen import deadline_ny
from walk_forward import OUT, apply_spread_override, feature_names, fold_masks

YEARS = range(2020, 2025)
LON = ZoneInfo("Europe/London")
COST = {"XAUUSD": (0.25, 7.0 / 100), "EURUSD": (0.15e-4, 5.0 / 100_000)}     # (spread, commission) in price
PIP = 1e-4
ML_MODELS = ("logreg L2-CV+Platt", "lightgbm")
ML_MIN_TRADES = 200


@njit(cache=True)
def resolve(t, side, stop_d, tgt_r, deadline, limit, fill_by, ts, bo, bh, bl, ao, ah, al):
    """Entry px, exit px, entry ts, exit ts per trade (nan entry = not traded). See the module docstring."""
    n, m = len(t), len(ts)
    e_px, x_px = np.full(n, np.nan), np.full(n, np.nan)
    t_in, t_out = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    for k in range(n):
        s = side[k]
        j = np.searchsorted(ts, t[k])
        if j >= m:
            continue
        if np.isnan(limit[k]):
            if ts[j] - t[k] > 900:
                continue
            e = ao[j] if s > 0 else bo[j]
            ref = e
        else:
            ref, e = limit[k], np.nan
            while j < m and ts[j] < fill_by[k]:
                if s > 0 and al[j] <= ref:
                    e = min(ref, ao[j])
                    break
                if s < 0 and bh[j] >= ref:
                    e = max(ref, bo[j])
                    break
                j += 1
            if np.isnan(e) or j >= m:
                continue
        if ts[j] >= deadline[k]:
            continue
        stop = ref - s * stop_d[k]
        tgt = ref + s * tgt_r[k] * stop_d[k]
        first = j
        x, tx = np.nan, 0
        while j < m:
            if ts[j] >= deadline[k]:
                x, tx = (bo[j] if s > 0 else ao[j]), ts[j]
                break
            if s > 0:
                if bl[j] <= stop:
                    x = min(stop, bo[j])
                elif tgt_r[k] > 0 and j > first and bh[j] >= tgt:
                    x = tgt
            else:
                if ah[j] >= stop:
                    x = max(stop, ao[j])
                elif tgt_r[k] > 0 and j > first and al[j] <= tgt:
                    x = tgt
            if not np.isnan(x):
                tx = ts[j] + 60
                break
            j += 1
        if np.isnan(x):
            continue
        e_px[k], x_px[k], t_in[k], t_out[k] = e, x, ts[first], tx
    return e_px, x_px, t_in, t_out


# ---- calendar helpers ----------------------------------------------------------------------
DAYS = np.arange("2020-01-01", "2025-01-01", dtype="datetime64[D]")
DAYS = DAYS[(DAYS.astype(np.int64) + 3) % 7 < 5]                                # Mon-Fri


def at(days, minute: int, tz) -> np.ndarray:
    """Epoch seconds of local wall time `minute` on each date in tz."""
    idx = pd.DatetimeIndex(days.astype("datetime64[ns]")) + pd.Timedelta(minutes=minute)
    return (idx.tz_localize(tz).asi8 // 10**9).astype(np.int64)


def hm(s: str) -> int:
    return int(s[:2]) * 60 + int(s[3:])


def px_at(A, t) -> np.ndarray:
    """Bid open of the first M1 bar at/after t, if within 15 minutes."""
    j = np.minimum(np.searchsorted(A["ts"], t), len(A["ts"]) - 1)
    return np.where((A["ts"][j] >= t) & (A["ts"][j] - t <= 900), A["bid_o"][j], np.nan)


def last_closed(b, tf, t) -> np.ndarray:
    """Index of the last tf-minute bar closed by t (-1 if none)."""
    return np.searchsorted(b["ts"] + tf * 60, t, side="right") - 1


def month_ends(A, days, tz=LON, minute=16 * 60) -> np.ndarray:
    """Mask of days that are the last trading day of their month (trading = a bar at minute local)."""
    ok = np.isfinite(px_at(A, at(days, minute, tz)))
    last = np.zeros(len(days), dtype=bool)
    mon = days.astype("datetime64[M]")
    for mm in np.unique(mon[ok]):
        last[np.flatnonzero(ok & (mon == mm))[-1]] = True
    return last


def trades(t, side, stop_d, deadline, tgt_r=0.0, limit=np.nan, fill_by=0) -> dict:
    n = len(t)
    f = lambda v, dt: np.broadcast_to(np.asarray(v, dtype=dt), (n,)).copy()   # noqa: E731
    out = {"t": f(t, np.int64), "side": f(side, np.int64), "stop_d": f(stop_d, np.float64),
           "deadline": f(deadline, np.int64), "tgt_r": f(tgt_r, np.float64), "limit": f(limit, np.float64),
           "fill_by": f(fill_by, np.int64)}
    ok = np.isfinite(out["stop_d"]) & (out["stop_d"] > 0) & (out["side"] != 0)
    return {k: v[ok] for k, v in out.items()}


def subset(tr, mask) -> dict:
    return {k: v[mask] for k, v in tr.items()}


def rsi(c, n=14) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    au = pd.Series(np.where(d > 0, d, 0.0)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    ad = pd.Series(np.where(d < 0, -d, 0.0)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 - 100 / (1 + au / ad)


# ---- strategies ----------------------------------------------------------------------------
def xau_rows(A, m1):
    b15, b30, b240 = to_bars(m1, 15), to_bars(m1, 30), to_bars(m1, 240)
    a15 = atr(b15["h"], b15["l"], b15["c"])
    a1h = hourly_atr(b15["ts"], b15["h"], b15["l"], b15["c"], 15)
    rows = []

    # 1. Asian drift
    tday = trading_day_ids(b15["ts"])
    ud, start = np.unique(tday, return_index=True)
    dc = b15["c"][np.r_[start[1:], len(tday)] - 1]
    sma = pd.Series(dc).rolling(50).mean().to_numpy()
    for hour in (0, 1):
        t = at(DAYS, hour * 60, UTC)
        pos = np.searchsorted(ud, trading_day_ids(t)) - 1                     # prior trading day
        trend = np.where(pos >= 0, dc[np.maximum(pos, 0)] > sma[np.maximum(pos, 0)], False)
        i = last_closed(b15, 15, t)
        tr = trades(t, 1, np.where(i >= 0, 3 * a15[i], np.nan), at(DAYS, hm("06:30"), UTC))
        keep = trend[np.isin(t, tr["t"])]
        rows += [("xau_asian_drift", f"{hour:02d}:00 UTC all", "XAUUSD", tr),
                 ("xau_asian_drift", f"{hour:02d}:00 UTC close>SMA50", "XAUUSD", subset(tr, keep))]

    # 2. 30-min ORB + RSI(14, 30M), 7h exit
    r30 = rsi(b30["c"])
    for name, t_open in (("LD-B 08:00 London", at(DAYS, 8 * 60, LON)), ("AS-B 00:00 UTC", at(DAYS, 0, UTC))):
        T, S, D = [], [], []
        for t0 in t_open:
            i = np.searchsorted(b30["ts"], t0)
            if i >= len(b30["ts"]) or b30["ts"][i] != t0:
                continue
            hi, lo = b30["h"][i], b30["l"][i]
            for k in range(i + 1, min(i + 9, len(b30["ts"]))):
                if b30["ts"][k] >= t0 + 30 * 60 + 4 * 3600:
                    break
                c = b30["c"][k]
                s = 1 if c > hi and r30[k] > 50 else -1 if c < lo and r30[k] < 50 else 0
                if s:
                    T.append(b30["ts"][k] + 1800), S.append(s), D.append(c - lo if s > 0 else hi - c)
                    break
        T = np.array(T, dtype=np.int64)
        tr = trades(T, S, D, T + 7 * 3600)
        rows.append(("xau_orb_rsi", name, "XAUUSD", tr))
        if name.startswith("AS"):
            rows.append(("xau_orb_rsi", name + " longs", "XAUUSD", subset(tr, tr["side"] > 0)))

    # 3. Asian-range break 07-10 UTC in the 4H EMA50 trend, exit 16:50 NY
    ema = pd.Series(b240["c"]).ewm(span=50, adjust=False).mean().to_numpy()
    date, mins = b15["ts"] // 86400, (b15["ts"] % 86400) // 60
    T, S, D = [], [], []
    for d in np.unique(date):
        idx = np.flatnonzero(date == d)
        asia, win = idx[mins[idx] < 7 * 60], idx[(mins[idx] >= 7 * 60) & (mins[idx] < 10 * 60)]
        if len(asia) < 20 or not len(win):
            continue
        hi, lo = b15["h"][asia].max(), b15["l"][asia].min()
        for k in win:
            tc = b15["ts"][k] + 900
            j = last_closed(b240, 240, tc)
            if j < 50:
                continue
            up = b240["c"][j] > ema[j]
            c, pc = b15["c"][k], b15["c"][k - 1]
            s = 1 if up and c > hi >= pc else -1 if not up and c < lo <= pc else 0
            if s:
                T.append(tc), S.append(s), D.append(2 * a1h[k])
                break
    T = np.array(T, dtype=np.int64)
    rows.append(("xau_asian_brk_4h", "07-10 UTC, 4H EMA50", "XAUUSD",
                 trades(T, S, D, [deadline_ny(x, False) for x in T])))

    # 4. COMEX last 30 minutes
    t13, t1330 = at(DAYS, 13 * 60, NY), at(DAYS, hm("13:30"), NY)
    p13, p1330 = px_at(A, t13), px_at(A, t1330)
    ok = np.isfinite(p13) & np.isfinite(p1330)
    t13, p13, p1330 = t13[ok], p13[ok], p1330[ok]
    ret = np.r_[np.nan, p13[1:] / p1330[:-1] - 1]
    sig = pd.Series(ret).rolling(60).std().shift(1).to_numpy()
    i = last_closed(b15, 15, t13)
    tr = trades(t13, np.sign(np.nan_to_num(ret)), 2 * a1h[i], t1330[ok])
    big = (np.abs(ret) > 0.5 * sig)[np.isin(t13, tr["t"])]
    rows += [("xau_comex_last30", "all", "XAUUSD", tr), ("xau_comex_last30", "|ret|>0.5sd", "XAUUSD", subset(tr, big))]
    return rows


def eur_rows(A, m1):
    rows = []
    me = month_ends(A, DAYS)
    stop = 15 * PIP

    # 5. pre-ECB-fix short
    d = DAYS[~me]
    rows.append(("eur_pre_ecb_fix", "08:00-13:15 London, no month-end", "EURUSD",
                 trades(at(d, 8 * 60, LON), -1, stop, at(d, hm("13:15"), LON))))

    # 6. London 4pm fix W legs
    rows += [("eur_london_fix_w", "leg A short 13:15-16:00 L", "EURUSD",
              trades(at(DAYS, hm("13:15"), LON), -1, stop, at(DAYS, 16 * 60, LON))),
             ("eur_london_fix_w", "leg B long 16:00 L-17:00 NY", "EURUSD",
              trades(at(DAYS, 16 * 60, LON), 1, stop, at(DAYS, 17 * 60, NY))),
             ("eur_london_fix_w", "leg B' long 16:00-17:00 L", "EURUSD",
              trades(at(DAYS, 16 * 60, LON), 1, stop, at(DAYS, 17 * 60, LON)))]

    # 7. month-end fix fade
    d = DAYS[me]
    move = px_at(A, at(d, 16 * 60, LON)) - px_at(A, at(d, 15 * 60, LON))
    rows.append(("eur_monthend_fix", "fade 15-16 L, 16:00 L-17:00 NY", "EURUSD",
                 trades(at(d, 16 * 60, LON), -np.sign(np.nan_to_num(move)), stop, at(d, 17 * 60, NY))))

    # 8. Asian sweep + 15M FVG pullback
    b = to_bars(m1, 15)
    day, mins = _local(b["ts"], LON)
    h, l, c = b["h"], b["l"], b["c"]
    T, S, D, LIM, FB = [], [], [], [], []
    for dd in np.unique(day):
        idx = np.flatnonzero(day == dd)
        asia, win = idx[mins[idx] < 7 * 60], idx[(mins[idx] >= 7 * 60) & (mins[idx] < 10 * 60)]
        if len(asia) < 20 or not len(win):
            continue
        ahi, alo = h[asia].max(), l[asia].min()
        state, ext, s0 = 0, np.nan, -1
        for i in win:
            if not state:
                if h[i] > ahi and l[i] < alo:
                    break
                if h[i] > ahi:
                    state, ext, s0 = -1, h[i], i
                elif l[i] < alo:
                    state, ext, s0 = 1, l[i], i
                continue
            ext = max(ext, h[i]) if state < 0 else min(ext, l[i])
            if i - 2 < s0:
                continue
            if state < 0 and h[i] < l[i - 2] and c[i] < ahi:
                lim = h[i]
            elif state > 0 and l[i] > h[i - 2] and c[i] > alo:
                lim = l[i]
            else:
                continue
            T.append(b["ts"][i] + 900), S.append(state), D.append(abs(ext - lim)), LIM.append(lim)
            FB.append(at(np.array([np.datetime64(int(dd), "D")]), 10 * 60, LON)[0])
            break
    T = np.array(T, dtype=np.int64)
    dl = [deadline_ny(x, False) for x in T]
    for rr in (1.5, 2.0):
        rows.append(("eur_asian_sweep_fvg", f"07-10 L, target {rr}R", "EURUSD", trades(T, S, D, dl, rr, LIM, FB)))
    return rows


# ---- evaluation ----------------------------------------------------------------------------
def arrays(m1) -> dict:
    a = {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64)}
    for x in "ohlc":
        a[f"bid_{x}"] = m1[f"bid_{x}"].to_numpy().astype(np.float64)
    return a


def run(tr, A, sym, mult) -> dict:
    spread, comm = COST[sym]
    s = spread * mult
    e, x, t_in, t_out = resolve(tr["t"], tr["side"], tr["stop_d"], tr["tgt_r"], tr["deadline"], tr["limit"],
                                tr["fill_by"], A["ts"], A["bid_o"], A["bid_h"], A["bid_l"], A["bid_o"] + s,
                                A["bid_h"] + s, A["bid_l"] + s)
    ok = np.isfinite(e)
    comm_r = comm * mult / tr["stop_d"][ok]
    r = (x[ok] - e[ok]) * tr["side"][ok] / tr["stop_d"][ok] - comm_r
    bps = (x[ok] - e[ok]) * tr["side"][ok] / e[ok] * 1e4
    return {"ok": ok, "r": r, "bps": bps, "comm_r": comm_r, "t_in": t_in[ok], "t_out": t_out[ok],
            "side": tr["side"][ok], "e": e[ok], "x": x[ok]}


def year_of(ts) -> np.ndarray:
    return np.asarray(ts).astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970


def control(tr, A, sym, k, rng) -> dict:
    """Random time (same year) + random direction, same hold, stop fraction, target and costs."""
    ts, m = A["ts"], len(A["ts"])
    yr = year_of(tr["t"])
    ref = px_at(A, tr["t"])
    keep = np.isfinite(ref)
    tr, yr, ref = subset(tr, keep), yr[keep], ref[keep]
    hold = tr["deadline"] - tr["t"]
    frac = tr["stop_d"] / ref
    lo = {y: np.searchsorted(ts, int(datetime(y, 1, 1, tzinfo=UTC).timestamp())) for y in YEARS}
    hi = {y: np.searchsorted(ts, int(datetime(y + 1, 1, 1, tzinfo=UTC).timestamp())) for y in YEARS}
    n = len(yr)
    draws = np.stack([rng.integers(lo[y], hi[y], 4 * k) for y in yr]) if n else np.zeros((0, 4 * k), int)
    ct = ts[draws]
    end = ct + hold[:, None]
    j = np.minimum(np.searchsorted(ts, end), m - 1)
    valid = (ts[j] >= end) & (ts[j] - end <= 3600)
    pick = np.argsort(~valid, axis=1, kind="stable")[:, :k]
    rows = np.arange(n)[:, None]
    ci = draws[rows, pick][valid[rows, pick]]
    rep = np.repeat(np.arange(n), k).reshape(n, k)[valid[rows, pick]]
    ctr = trades(ts[ci], rng.choice([-1, 1], len(ci)), frac[rep] * A["bid_o"][ci], ts[ci] + hold[rep], tr["tgt_r"][rep])
    return run(ctr, A, sym, 1.0)


def tstat(r) -> float:
    return r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 2 else np.nan


def screen_row(strategy, variant, sym, tr, A, L, k, rng) -> tuple[dict, dict]:
    g, b, s = run(tr, A, sym, 0.0), run(tr, A, sym, 1.0), run(tr, A, sym, 1.5)
    r = b["r"]
    taken, ret = simulate_account(b["t_in"], b["t_out"], trading_day_ids(b["t_in"]), r, b["comm_r"],
                                  np.full(len(r), np.nan), L, 1.0)
    c = control(tr, A, sym, k, rng)
    yr, cyr = year_of(b["t_in"]), year_of(c["t_in"])
    ev_y = {y: r[yr == y].mean() if (yr == y).any() else np.nan for y in YEARS}
    cev_y = {y: c["r"][cyr == y].mean() if (cyr == y).any() else np.nan for y in YEARS}
    n = len(r)
    ev, gross = (r.mean(), g["r"].mean()) if n else (np.nan, np.nan)
    row = {"strategy": strategy, "variant": variant, "trades": n, "win": (r > 0).mean() if n else np.nan,
           "gross_bps": g["bps"].mean() if n else np.nan, "gross_R": gross, "net_R": ev, "t": tstat(r),
           "pf": profit_factor(r) if n else np.nan, "mdd_pct": max_drawdown_pct(ret),
           "pos_yrs": int(sum(v > 0 for v in ev_y.values())), "net_R_1.5x": s["r"].mean() if n else np.nan,
           "ctrl_R": c["r"].mean() if len(c["r"]) else np.nan,
           "beat_yrs": int(sum(ev_y[y] > cev_y[y] for y in YEARS)),
           "ev_long": r[b["side"] > 0].mean() if (b["side"] > 0).any() else np.nan,
           "ev_short": r[b["side"] < 0].mean() if (b["side"] < 0).any() else np.nan}
    cost = gross - ev
    row["survivor"] = bool((ev >= 0 or (ev >= -0.01 and gross >= 1.5 * cost)) and row["beat_yrs"] >= 3)
    yrow = {"strategy": strategy, "variant": variant,
            **{f"ev_{y}": ev_y[y] for y in YEARS}, **{f"ctrl_{y}": cev_y[y] for y in YEARS}}
    return row, {"y": yrow, "res": b, "tr": tr, "ok": b["ok"]}


# ---- step 2 --------------------------------------------------------------------------------
def ml_rows(name, sym, keep, m1, L, cfg):
    b15 = to_bars(m1, 15)
    f = bar_features(b15, 15, cfg["atr_period"], cfg["displacement_k"], context=True)
    res, tr = keep["res"], subset(keep["tr"], keep["ok"])
    idx = last_closed(b15, 15, tr["t"])
    X = vectors(f, np.maximum(idx, 0), res["side"], feature_names(cfg))
    good = (idx >= 0) & np.isfinite(X).all(axis=1)
    ev = {"t0": res["t_in"][good], "t1": res["t_out"][good], "X": X[good], "r_net": res["r"][good],
          "comm_r": res["comm_r"][good], "y": (res["r"][good] > 0).astype(np.int8)}
    ev["day"] = trading_day_ids(ev["t0"])
    promo, emb, out = cfg["promotion"], cfg["embargo_h"] * 3600, []
    for w in ("24mo", "36mo"):
        wins = windows(int(ev["t0"].min()), int(ev["t0"].max()), w, cfg["test"])
        for model in ML_MODELS:
            prob, fold, base0, *_ = run_wfo(ev, cfg, MODELS[model], w)
            tested = fold >= 0
            sel = np.zeros(len(prob), dtype=bool)
            for kk in np.unique(fold[tested]):
                trm, _ = fold_masks(ev["t0"], ev["t1"], *wins[kk], emb)
                r = ev["r_net"][trm]
                aw, al = r[r > 0].mean(), -r[r <= 0].mean()
                sel |= (fold == kk) & (prob > al / (aw + al))
            out.append({"strategy": name, "window": w, "model": model,
                        **metrics(ev, cfg, sel, tested, prob, fold, base0, L, 1.0, promo, range(2022, 2025))})
        out.append({"strategy": name, "window": w, "model": "every signal",
                    **metrics(ev, cfg, tested, tested, np.full(len(prob), np.nan), fold, base0, L, 1.0, promo,
                              range(2022, 2025))})
    return out


def load(sym):
    m1 = load_m1([DATA / f"{sym.lower()}_m1_{y}.parquet" for y in YEARS])
    assert m1["ts"].max() < datetime(2025, 1, 1, tzinfo=UTC), "2025+ must stay sealed"
    return apply_spread_override(m1, 0.0)            # signal bars on the bid; spreads added in run()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controls", type=int, default=20)
    ap.add_argument("--no-ml", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    rng = np.random.default_rng(7)
    rows, yrows, keep, data = [], [], {}, {}
    for sym, build in (("XAUUSD", xau_rows), ("EURUSD", eur_rows)):
        m1 = load(sym)
        A = arrays(m1)
        data[sym] = m1
        print(f"{sym}: {m1.height:,} M1 bars {m1['ts'].min():%Y-%m-%d}..{m1['ts'].max():%Y-%m-%d}; "
              f"spread {COST[sym][0]:g} + commission {COST[sym][1]:g} (price units)", flush=True)
        for strategy, variant, s, tr in build(A, m1):
            row, extra = screen_row(strategy, variant, s, tr, A, L, args.controls, rng)
            rows.append(row)
            yrows.append(extra["y"])
            keep[(strategy, variant)] = (s, extra)
            print(f"  {strategy:20s} {variant:34s} n {row['trades']:5d}  net {row['net_R']:+.3f}R  "
                  f"t {row['t']:+.2f}  ctrl {row['ctrl_R']:+.3f}R  beat {row['beat_yrs']}/5", flush=True)
    df, ydf = pd.DataFrame(rows), pd.DataFrame(yrows)
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 200,
                  "display.float_format", "{:.3f}".format)
    print("\n== STEP 1: rules only, 2020-2024 (net of costs; MDD = continuous account at 0.5% risk) ==")
    print(df.to_string(index=False))
    print("\n== net EV by year: strategy vs random control ==")
    print(ydf.to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "report_strategies_screen.csv", index=False)
    ydf.to_csv(OUT / "report_strategies_screen_years.csv", index=False)
    surv = df[df.survivor]
    print(f"\nsurvivors: {len(surv)}" + "".join(f"\n  {a} / {b}" for a, b in zip(surv.strategy, surv.variant)))
    if args.no_ml or surv.empty:
        print("\n== STEP 2: not run (" + ("--no-ml" if args.no_ml else "no survivors") + ") ==")
        return
    cfg = {**load_config(), "context_features": True, "exclude_features": ["spread_atr"], "test": "1mo"}
    ml = []
    for a, b, n in zip(surv.strategy, surv.variant, surv.trades):
        if n < ML_MIN_TRADES:
            print(f"  {a} / {b}: {n} trades < {ML_MIN_TRADES}, too few to train and test (gate needs 100 OOS)")
            continue
        sym, extra = keep[(a, b)]
        ml += ml_rows(f"{a} / {b}", sym, extra, data[sym], L, cfg)
    mdf = pd.DataFrame(ml)
    mdf.to_csv(OUT / "report_strategies_ml.csv", index=False)
    print("\n== STEP 2: ML meta-labeling on survivors (test months only) ==")
    print(mdf.drop(columns=["gate"]).to_string(index=False))
    print(mdf[["strategy", "window", "model", "gate"]].to_string(index=False))


if __name__ == "__main__":
    main()
