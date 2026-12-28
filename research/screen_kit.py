"""Shared plumbing for the real BID/ASK rule screens (nas100_ib_ivb_screen, usdjpy_gotobi_screen).

Execution on M1 bid/ask: market entry at the first M1 open at/after t (ask for buys, bid for sells; skipped if
> 15 min late); limit (kind 1) fills when the ask (buys) / bid (sells) trades through the order price before
fill_by, stop entry (kind 2) when the ask / bid trades through it the other way, both at the order price or a
better / worse open. Stop and target are absolute prices (NaN = none); stops are checked from the entry bar, the
target from the next bar, stop first inside one bar, gaps fill at the open. Deadline exit at the open of the
first M1 bar at/after the deadline. Longs exit on the bid, shorts on the ask.
"""
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from scipy.stats import t as tdist

from backtest import load_m1, max_drawdown_pct, profit_factor, simulate_account
from msle.features import NY, trading_day_ids

MARKET, LIMIT, STOP = 0, 1, 2


def load_bid_ask(paths) -> dict:
    """M1 bid/ask arrays from full BID+ASK files; refuses 2025+ bars and bid-only files."""
    m1 = load_m1(paths)
    assert m1["ts"].max() < datetime(2025, 1, 1, tzinfo=UTC), "2025+ must stay sealed"
    if m1["ask_c"].null_count():
        raise SystemExit(f"{m1['ask_c'].null_count():,} bid-only bars: this screen needs the full BID+ASK download")
    a = {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64), "volume": m1["volume"].to_numpy()}
    for side in ("bid", "ask"):
        for x in "ohlc":
            a[f"{side}_{x}"] = m1[f"{side}_{x}"].to_numpy().astype(np.float64)
    return a


def frame(a: dict) -> pl.DataFrame:
    return pl.DataFrame({k: v for k, v in a.items()}).with_columns(
        pl.from_epoch("ts", time_unit="s").dt.replace_time_zone("UTC"))


def widen(a: dict, k: float) -> dict:
    """Spread scaled by k around mid, bar by bar."""
    out = dict(a)
    for x in "ohl":
        mid, half = (a[f"bid_{x}"] + a[f"ask_{x}"]) / 2, (a[f"ask_{x}"] - a[f"bid_{x}"]) / 2
        out[f"bid_{x}"], out[f"ask_{x}"] = mid - k * half, mid + k * half
    return out


def mid_only(a: dict) -> dict:
    return widen(a, 0.0)


@njit(cache=True)
def _resolve(t, side, stop, tgt, deadline, order_px, kind, fill_by, ts, bo, bh, bl, ao, ah, al):
    n, m = len(t), len(ts)
    e_px, x_px = np.full(n, np.nan), np.full(n, np.nan)
    t_in, t_out, why = np.zeros(n, np.int64), np.zeros(n, np.int64), np.full(n, -1, np.int8)
    for k in range(n):
        s = side[k]
        j = np.searchsorted(ts, t[k])
        if j >= m:
            continue
        e = np.nan
        if kind[k] == 0:
            if ts[j] - t[k] <= 900:
                e = ao[j] if s > 0 else bo[j]
        else:
            p = order_px[k]
            while j < m and ts[j] < fill_by[k]:
                if kind[k] == 1:
                    if s > 0 and al[j] <= p:
                        e = min(p, ao[j])
                    elif s < 0 and bh[j] >= p:
                        e = max(p, bo[j])
                else:
                    if s > 0 and ah[j] >= p:
                        e = max(p, ao[j])
                    elif s < 0 and bl[j] <= p:
                        e = min(p, bo[j])
                if not np.isnan(e):
                    break
                j += 1
        if np.isnan(e) or j >= m or ts[j] >= deadline[k]:
            continue
        first, x, w = j, np.nan, -1
        while j < m:
            if ts[j] >= deadline[k]:
                x, w = (bo[j] if s > 0 else ao[j]), 0
                t_out[k] = ts[j]
                break
            if s > 0:
                if bl[j] <= stop[k]:
                    x, w = min(stop[k], bo[j]), 1
                elif j > first and bh[j] >= tgt[k]:
                    x, w = tgt[k], 2
            else:
                if ah[j] >= stop[k]:
                    x, w = max(stop[k], ao[j]), 1
                elif j > first and al[j] <= tgt[k]:
                    x, w = tgt[k], 2
            if w >= 0:
                t_out[k] = ts[j] + 60
                break
            j += 1
        if w < 0:
            continue
        e_px[k], x_px[k], t_in[k], why[k] = e, x, ts[first], w
    return e_px, x_px, t_in, t_out, why


def trades(t, side, stop=np.nan, tgt=np.nan, deadline=0, order_px=np.nan, kind=MARKET, fill_by=0, r_unit=np.nan):
    """Trade spec. r_unit: 1R in price; NaN = |entry - stop|. NaN stop = none (r_unit then required)."""
    n = len(t)
    f = lambda v, dt: np.broadcast_to(np.asarray(v, dtype=dt), (n,)).copy()   # noqa: E731
    sd = f(side, np.int64)
    st, tg = f(stop, np.float64), f(tgt, np.float64)
    st = np.where(np.isnan(st), -np.inf * sd, st)          # no stop: unreachable
    tg = np.where(np.isnan(tg), np.inf * sd, tg)           # no target: unreachable
    return {"t": f(t, np.int64), "side": sd, "stop": st, "tgt": tg, "deadline": f(deadline, np.int64),
            "order_px": f(order_px, np.float64), "kind": f(kind, np.int64), "fill_by": f(fill_by, np.int64),
            "r_unit": f(r_unit, np.float64)}


def subset(tr, mask):
    return {k: v[mask] for k, v in tr.items()}


def run(tr, a, comm=0.0) -> dict:
    """Resolve; comm = commission per unit of price per round trip (price units, may be an array)."""
    e, x, t_in, t_out, why = _resolve(tr["t"], tr["side"], tr["stop"], tr["tgt"], tr["deadline"], tr["order_px"],
                                      tr["kind"], tr["fill_by"], a["ts"], a["bid_o"], a["bid_h"], a["bid_l"],
                                      a["ask_o"], a["ask_h"], a["ask_l"])
    ok = np.isfinite(e)
    s = tr["side"][ok]
    R = np.where(np.isfinite(tr["r_unit"][ok]), tr["r_unit"][ok], np.abs(e[ok] - tr["stop"][ok]))
    c = np.broadcast_to(np.asarray(comm, dtype=np.float64), ok.shape)[ok]
    return {"ok": ok, "r": (x[ok] - e[ok]) * s / R - c / R, "bps": ((x[ok] - e[ok]) * s - c) / e[ok] * 1e4,
            "R": R, "comm_r": c / R, "t_in": t_in[ok], "t_out": t_out[ok], "side": s, "why": why[ok], "e": e[ok],
            "x": x[ok], "stop": tr["stop"][ok]}


def bh_q(p) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    q = np.empty(len(p))
    q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def year_of(ts):
    return np.asarray(ts).astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970


def metrics(res, L, years) -> dict:
    r, n = res["r"], len(res["r"])
    if n < 3:
        return {"trades": n}
    taken, ret = simulate_account(res["t_in"], res["t_out"], trading_day_ids(res["t_in"]), r, res["comm_r"],
                                  np.full(n, np.nan), L, 1.0)
    t = r.mean() / (r.std(ddof=1) / np.sqrt(n))
    yr = year_of(res["t_in"])
    top = np.sort(ret)[::-1]
    out = {"trades": n, "win": (r > 0).mean(), "net_R": r.mean(), "net_bps": res["bps"].mean(), "t": t,
           "p": 1 - tdist.cdf(t, n - 1), "pf": profit_factor(r), "mdd_pct": max_drawdown_pct(ret),
           "total_pct": (np.prod(1 + ret) - 1) * 100, "excl_top10_pct": (np.prod(1 + top[10:]) - 1) * 100,
           "pos_yrs": int(sum(r[yr == y].mean() > 0 for y in years if (yr == y).any())),
           "tgt_hit": (res["why"] == 2).mean(), "stop_hit": (res["why"] == 1).mean()}
    out.update({f"ev_{y}": r[yr == y].mean() if (yr == y).any() else np.nan for y in years})
    return out


def random_direction(res, tr, a, comm, rng, draws=500) -> tuple[float, float]:
    """Same entry times, 1R, stop and target distances, market entries, random side. (mean control R, p)."""
    ok = np.flatnonzero(res["ok"])
    t = res["t_in"]
    n = len(t)
    both = np.full((2, n), np.nan)
    for i, s in enumerate((1, -1)):
        ref = a["ask_o"][np.searchsorted(a["ts"], t)] if s > 0 else a["bid_o"][np.searchsorted(a["ts"], t)]
        sd = np.abs(tr["stop"][ok] - res["e"])
        td = np.abs(tr["tgt"][ok] - res["e"])
        c = trades(t, s, np.where(np.isfinite(sd), ref - s * sd, np.nan), np.where(np.isfinite(td), ref + s * td, np.nan),
                   tr["deadline"][ok], r_unit=res["R"])
        rr = run(c, a, comm)
        both[i, rr["ok"]] = rr["r"]
    good = np.isfinite(both).all(0)
    pick = rng.integers(0, 2, size=(draws, good.sum()))
    cm = np.where(pick == 0, both[0, good], both[1, good]).mean(1)
    return float(cm.mean()), float((cm >= res["r"].mean()).mean())


TRADES_DIR = Path(__file__).resolve().parent / "out" / "trades"


def slug(*parts) -> str:
    import re                                                   # noqa: PLC0415
    return "__".join(re.sub(r"[^a-z0-9]+", "_", str(p).lower()).strip("_") for p in parts)


def export_trades(key, label, symbol, source, *, t_in, t_out, side, entry, stop, exit, r, r_gross, cost_r, R, why,
                  out=None, extra=None, meta=None) -> Path:
    """Trade-level artifact for the dashboard: <key>.csv (one row per trade) + <key>.json (what it is).
    stop: absolute price (NaN = none); r: net R; r_gross: the same trade on mid prices (its path can differ: a
    stop the bid/ask touches may not be touched by mid); cost_r: the round-trip cost in R (one spread at entry +
    commission), for cost stress as r - (k - 1) * cost_r; R: 1R in price; why 0 time 1 stop 2 target.
    extra: more per-trade columns (e.g. a pair's second leg, risk_scale); meta: more fields for <key>.json."""
    import pandas as pd                                         # noqa: PLC0415
    out = Path(out or TRADES_DIR)
    t_in = np.asarray(t_in, dtype=np.int64)
    assert len(t_in) == 0 or t_in.max() < int(datetime(2025, 1, 1, tzinfo=UTC).timestamp()), "2025+ must stay sealed"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"t_in": t_in, "t_out": np.asarray(t_out, dtype=np.int64), "side": np.asarray(side, dtype=np.int64),
                       "entry": entry, "stop": np.where(np.isfinite(stop), stop, np.nan), "exit": exit, "r": r,
                       "r_gross": r_gross, "cost_r": cost_r, "R": R, "why": np.asarray(why, dtype=np.int64),
                       **(extra or {})})
    df.to_csv(out / f"{key}.csv", index=False)
    meta = {"key": key, "label": label, "symbol": symbol, "source": source, "trades": len(df),
            "net_R": float(np.mean(r)) if len(df) else None, "generated": datetime.now(UTC).isoformat(timespec="seconds"), **(meta or {})}
    (out / f"{key}.json").write_text(json.dumps(meta, indent=1))
    return out / f"{key}.csv"


def export_res(key, label, symbol, source, tr, a, comm=0.0, out=None) -> Path:
    """export_trades for a screen_kit trade spec: net on a, gross on mid prices (same trades)."""
    res, g = run(tr, a, comm), run(tr, mid_only(a))
    both = res["ok"] & g["ok"]
    keep, keep_g = both[res["ok"]], both[g["ok"]]
    pick = {k: v[keep] for k, v in res.items() if k != "ok"}
    j = np.searchsorted(a["ts"], pick["t_in"])
    cost_r = (a["ask_o"][j] - a["bid_o"][j]) / pick["R"] + pick["comm_r"]
    return export_trades(key, label, symbol, source, t_in=pick["t_in"], t_out=pick["t_out"], side=pick["side"],
                         entry=pick["e"], stop=pick["stop"], exit=pick["x"], r=pick["r"], r_gross=g["r"][keep_g],
                         cost_r=cost_r, R=pick["R"], why=pick["why"], out=out)


# ---- shared by the rule-engine screens (pairs_trading_screen, topdown_structure_gp) ---------------------------
def et_local(ts) -> np.ndarray:
    """Epoch seconds shifted to New York wall-clock seconds (DST-aware, per hour)."""
    ts = np.asarray(ts, dtype=np.int64)
    hours, inv = np.unique(ts // 3600, return_inverse=True)
    off = np.array([datetime.fromtimestamp(int(x) * 3600, UTC).astimezone(NY).utcoffset().total_seconds()
                    for x in hours], dtype=np.int64)
    return ts + off[inv]


def et_minute(ts) -> np.ndarray:
    return (et_local(ts) % 86400) // 60


def et_weekday(ts) -> np.ndarray:
    """Mon 0 .. Sun 6 (ET wall clock)."""
    return (et_local(ts) // 86400 + 3) % 7


def hhmm(s) -> int:
    h, m = map(int, str(s).split(":"))
    return h * 60 + m


def summary(r, r_gross, cost_r, t_in, years=range(2020, 2025)) -> dict:
    """Trades, win rate, gross / net R, t, PF, 1.5x cost stress (r - 0.5 cost_r), per-year net R."""
    r, n = np.asarray(r, dtype=np.float64), len(r)
    if n < 3:
        return {"trades": n}
    t = r.mean() / (r.std(ddof=1) / np.sqrt(n)) if r.std() else np.nan
    yr = year_of(t_in)
    return {"trades": n, "win": float((r > 0).mean()), "gross_R": float(np.mean(r_gross)), "net_R": float(r.mean()),
            "sum_R": float(r.sum()), "t": float(t), "p": float(1 - tdist.cdf(t, n - 1)), "pf": float(profit_factor(r)),
            "net_R_1.5x": float((r - 0.5 * np.asarray(cost_r)).mean()),
            **{f"ev_{y}": float(r[yr == y].mean()) if (yr == y).any() else np.nan for y in years},
            **{f"n_{y}": int((yr == y).sum()) for y in years}}


def daily_corr(t_in, r, keys, trades_dir=None) -> dict:
    """Daily (NY day) summed-R correlation against other exported streams, over days either traded."""
    import pandas as pd                                         # noqa: PLC0415
    me = pd.Series(np.asarray(r, dtype=np.float64), index=trading_day_ids(t_in)).groupby(level=0).sum()
    out = {}
    for k in keys:
        p = Path(trades_dir or TRADES_DIR) / f"{k}.csv"
        if not p.exists():
            out[k] = None
            continue
        df = pd.read_csv(p)
        o = pd.Series(df["r"].to_numpy(), index=trading_day_ids(df["t_in"].to_numpy())).groupby(level=0).sum()
        days = me.index.union(o.index)
        a, b = me.reindex(days, fill_value=0.0), o.reindex(days, fill_value=0.0)
        out[k] = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None
    return out


def typed(p: dict, defaults: dict) -> dict:
    """Cast UI / CLI values to the default's type (2 -> 2.0 for a float), so keys and checks are stable."""
    out = {}
    for k, v in p.items():
        d = defaults.get(k)
        if v is None or d is None or isinstance(d, str):
            out[k] = v
        elif isinstance(d, bool):
            out[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
        elif isinstance(d, int):
            if float(v) != int(float(v)):
                raise ValueError(f"{k} must be a whole number")
            out[k] = int(float(v))
        else:
            out[k] = float(v)
    return out
