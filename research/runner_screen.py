"""Zero-ML Stage A screen: uncapped trailing-stop runners, 2020-2024 only (2025-2026 stay sealed).

    python research/runner_screen.py

Reads only research/data/xauusd_m1_2020..2024.parquet. Constant spread 0.25 (bid-only history),
$7/lot, no model, no fixed take-profit. 14 configurations, fixed before the first run:

  asian_breakout_runner  15m or 1h bars. Asian range = 00:00-07:00 UTC high/low of that UTC date; the
                         first bar in the London/NY session windows whose close crosses it (previous close
                         inside) enters in the break's direction. At most one per UTC date.
  pdhl_breakout          1h bars. The first session bar close crossing the prior trading day's high or
                         low (17:00 New York days). At most one per trading day.
  donchian_1h            1h bars, 20 or 40 bar channel of the previous bars; a close crossing it (previous
                         close inside the previous channel) during the session windows. Intraday: flat at
                         16:50 New York. Overnight: held until the stop or Friday 16:50 New York, paying swap.

Exits: initial stop 2.0 x 1H ATR (Wilder 14 of 1h bars at the signal close; 1R). The trailing stop is
best price since entry -/+ trail x 1H ATR (trail 2.0 or 3.0), raised only after each M1 bar closes, never
loosened; gaps through it fill at the open. Forced exit at 16:50 New York (intraday). Buys exit on the
bid, sells on the ask. One position at a time through the account rules (0.5% risk, 2% daily cap, 3-loss
tilt; the 8% floor is off so drawdowns are measured, not cut short).

Swap (overnight only, an assumption, not broker data): long -$50, short -$20 per lot per night, triple on
the Wednesday rollover; roughly 2023-24 XAUUSD levels, so conservative for 2020-21. FundingPips Master
closes positions overnight unless the Swing add-on is bought: overnight rows are not tradable there as is.
Live note: the engine's hard flatten is 20:30 UTC (15:30 New York in summer), earlier than 16:50 New York.
"""
import dataclasses
from datetime import UTC, datetime, time, timedelta

import numpy as np
import pandas as pd
from numba import njit

from backtest import DATA, load_m1, m1_arrays, max_drawdown_pct, profit_factor, simulate_account, to_bars
from msle.config import load_risk, load_session
from msle.features import NY, daily_context, hourly_atr, trading_day_ids
from msle.strategies.displacement import first_per_key, tradable
from walk_forward import OUT, apply_spread_override

YEARS = range(2020, 2025)
SPREAD, COMMISSION, CONTRACT = 0.25, 7.0, 100.0
INIT_ATR = 2.0
SWAP = {1: -50.0, -1: -20.0}                 # $ per lot per night (assumed), triple on Wednesday
FLAT_NY = time(16, 50)
GRID = ([("asian_breakout_runner", tf, None, "intraday", tr) for tf in (15, 60) for tr in (2.0, 3.0)]
        + [("pdhl_breakout", 60, None, "intraday", tr) for tr in (2.0, 3.0)]
        + [("donchian_1h", 60, n, mode, tr) for n in (20, 40) for mode in ("intraday", "overnight") for tr in (2.0, 3.0)])


@njit(cache=True)
def trail_exits(entry_ts, side, init_d, trail_d, deadline, ts, bo, bh, bl, ao, ah, al):
    """Market entry at the first M1 open at/after entry_ts; exit on the trailing stop or at the deadline.
    Returns entry, exit price, exit ts, reason (1 stop, 0 deadline, -2 no data)."""
    n, m = len(entry_ts), len(ts)
    entry, exit_px = np.full(n, np.nan), np.full(n, np.nan)
    exit_ts = np.zeros(n, dtype=np.int64)
    reason = np.full(n, -2, dtype=np.int8)
    for k in range(n):
        j = np.searchsorted(ts, entry_ts[k])
        if j >= m or ts[j] >= deadline[k]:
            continue
        s = side[k]
        e = ao[j] if s > 0 else bo[j]
        entry[k] = e
        stop = e - s * init_d[k]
        best = e
        while j < m:
            if ts[j] >= deadline[k]:
                exit_px[k], exit_ts[k], reason[k] = (bo[j] if s > 0 else ao[j]), ts[j], 0
                break
            if s > 0:
                if bo[j] <= stop:
                    exit_px[k], reason[k] = bo[j], 1
                elif bl[j] <= stop:
                    exit_px[k], reason[k] = stop, 1
                else:
                    best = max(best, bh[j])
                    stop = max(stop, best - trail_d[k])
            else:
                if ao[j] >= stop:
                    exit_px[k], reason[k] = ao[j], 1
                elif ah[j] >= stop:
                    exit_px[k], reason[k] = stop, 1
                else:
                    best = min(best, al[j])
                    stop = min(stop, best + trail_d[k])
            if reason[k] == 1:
                exit_ts[k] = ts[j] + 60
                break
            j += 1
    return entry, exit_px, exit_ts, reason


def deadline_ny(t: int, overnight: bool) -> int:
    d = datetime.fromtimestamp(int(t), UTC).astimezone(NY).date()
    if overnight:
        d += timedelta(days=(4 - d.weekday()) % 7)          # that week's Friday
    return int(datetime.combine(d, FLAT_NY, NY).timestamp())


def swap_nights(t_in, t_out) -> np.ndarray:
    """17:00 New York rollovers crossed, Wednesday counted three times."""
    d0, d1 = trading_day_ids(t_in), trading_day_ids(t_out)
    return np.array([sum(3 if (d + 3) % 7 == 2 else 1 for d in range(a + 1, b + 1)) for a, b in zip(d0, d1)])


def signals(b: dict, family: str, tf: int, n: int | None, session) -> tuple[np.ndarray, np.ndarray]:
    """(bar indices, sides) of the entries; entry at each bar's close."""
    ts, h, l, c = b["ts"], b["h"], b["l"], b["c"]
    prev_c = np.r_[np.nan, c[:-1]]
    if family == "asian_breakout_runner":
        date, mins = ts // 86400, (ts % 86400) // 60
        asia = mins + tf <= 7 * 60
        dates, start = np.unique(date[asia], return_index=True)
        hi = dict(zip(dates, np.maximum.reduceat(h[asia], start)))
        lo = dict(zip(dates, np.minimum.reduceat(l[asia], start)))
        up = np.array([hi.get(d, np.nan) if m_ >= 7 * 60 else np.nan for d, m_ in zip(date, mins)])
        dn = np.array([lo.get(d, np.nan) if m_ >= 7 * 60 else np.nan for d, m_ in zip(date, mins)])
        key = date
        lng, sht = (c > up) & (prev_c <= up), (c < dn) & (prev_c >= dn)
    elif family == "pdhl_breakout":
        ctx = daily_context(ts, h, l, c)
        up, dn, key = ctx["prev_h"], ctx["prev_l"], ctx["day"]
        lng, sht = (c > up) & (prev_c <= up), (c < dn) & (prev_c >= dn)
    else:
        hs, ls = pd.Series(h), pd.Series(l)
        up = hs.rolling(n).max().shift(1).to_numpy()
        dn = ls.rolling(n).min().shift(1).to_numpy()
        lng = (c > up) & (prev_c <= np.r_[np.nan, up[:-1]])
        sht = (c < dn) & (prev_c >= np.r_[np.nan, dn[:-1]])
        key = None
    side = np.where(lng, 1, np.where(sht, -1, 0))
    cand = np.flatnonzero(side)
    cand = cand[tradable(ts[cand] + tf * 60, session)]
    if key is not None:
        cand = first_per_key(cand, key)
    return cand, side[cand]


def run(m1, cfg, session, L):
    family, tf, n, mode, trail = cfg
    b = to_bars(m1, tf)
    a1h = hourly_atr(b["ts"], b["h"], b["l"], b["c"], tf)
    idx, side = signals(b, family, tf, n, session)
    ok = np.isfinite(a1h[idx])
    idx, side = idx[ok], side[ok]
    t_sig = b["ts"][idx] + tf * 60
    dl = np.array([deadline_ny(t, mode == "overnight") for t in t_sig], dtype=np.int64)
    a = m1_arrays(m1, 0.0)
    init_d, trail_d = INIT_ATR * a1h[idx], trail * a1h[idx]
    e, x, t1, why = trail_exits(t_sig, side.astype(np.int64), init_d, trail_d, dl, a["ts"], a["bid_o"], a["bid_h"],
                                a["bid_l"], a["ask_o"], a["ask_h"], a["ask_l"])
    good = why != -2
    t_in = np.array([a["ts"][np.searchsorted(a["ts"], t)] for t in t_sig[good]], dtype=np.int64)
    side, init_d, e, x, t1, why = side[good], init_d[good], e[good], x[good], t1[good], why[good]
    comm_r = COMMISSION / CONTRACT / init_d
    nights = swap_nights(t_in, t1) if mode == "overnight" else np.zeros(len(t_in), dtype=int)
    swap_r = nights * np.array([SWAP[s] for s in side]) / (CONTRACT * init_d)
    r_net = (x - e) * side / init_d - comm_r + swap_r
    taken, ret = simulate_account(t_in, t1, trading_day_ids(t_in), r_net, comm_r, np.full(len(t_in), np.nan), L, 1.0)
    return {"t_in": t_in[taken], "t1": t1[taken], "side": side[taken], "r": r_net[taken], "swap_r": swap_r[taken],
            "ret": ret, "signals": int(good.sum())}


def stats(r) -> dict:
    w, ls = r[r > 0], r[r <= 0]
    n = len(r)
    return {"trades": n, "win": (r > 0).mean() if n else np.nan, "avg_win": w.mean() if len(w) else np.nan,
            "avg_loss": ls.mean() if len(ls) else np.nan, "ev_r": r.mean() if n else np.nan,
            "pf": profit_factor(r) if n else np.nan}


def main():
    paths = [DATA / f"xauusd_m1_{y}.parquet" for y in YEARS]
    m1 = load_m1(paths)
    assert m1["ts"].max() < datetime(2025, 1, 1, tzinfo=UTC), "2025+ must stay sealed"
    m1 = apply_spread_override(m1, SPREAD)
    session = load_session()
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    print(f"{m1.height:,} M1 bars {m1['ts'].min():%Y-%m-%d}..{m1['ts'].max():%Y-%m-%d}; spread {SPREAD}, "
          f"${COMMISSION:g}/lot; swap long {SWAP[1]:+g} short {SWAP[-1]:+g} $/lot/night (overnight only)")
    rows, yrows = [], []
    for cfg in GRID:
        family, tf, n, mode, trail = cfg
        name = f"{family} {tf}m" + (f" N{n}" if n else "") + f" {mode} trail{trail:g}"
        res = run(m1, cfg, session, L)
        r, ret = res["r"], res["ret"]
        yr = res["t_in"].astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
        nn = len(r)
        rows.append({"config": name, "signals": res["signals"], **stats(r),
                     "t": r.mean() / (r.std(ddof=1) / np.sqrt(nn)) if nn > 2 else np.nan,
                     "ev_long": r[res["side"] > 0].mean(), "ev_short": r[res["side"] < 0].mean(),
                     "hold_h": ((res["t1"] - res["t_in"]) / 3600).mean(), "swap_r": res["swap_r"].mean(),
                     "total_pct": (np.prod(1 + ret) - 1) * 100, "mdd_pct": max_drawdown_pct(ret),
                     "pos_years": int(sum(r[yr == y].mean() > 0 for y in YEARS if (yr == y).any()))})
        for y in YEARS:
            m = yr == y
            yrows.append({"config": name, "year": y, **stats(r[m]), "mdd_pct": max_drawdown_pct(ret[m]) if m.any() else np.nan})
        print(f"  {name:48s} trades {nn:4d}  EV {rows[-1]['ev_r']:+.3f}R  t {rows[-1]['t']:+.2f}  "
              f"PF {rows[-1]['pf']:.2f}  MDD {rows[-1]['mdd_pct']:.1f}%", flush=True)
    s, y = pd.DataFrame(rows), pd.DataFrame(yrows)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200,
                  "display.float_format", "{:.3f}".format)
    print("\n== 2020-2024 pooled (continuous account) ==")
    print(s.to_string(index=False))
    print("\n== by year (MDD within the year) ==")
    print(y.to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "runner_screen_2020_2024.csv", index=False)
    y.to_csv(OUT / "runner_screen_2020_2024_years.csv", index=False)
    print("wrote", OUT / "runner_screen_2020_2024.csv")


if __name__ == "__main__":
    main()
