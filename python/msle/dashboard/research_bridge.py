"""Read-only bridge to research/: trade artifacts (research/out/trades, written by the screens through
screen_kit.export_trades), portfolio + Monte Carlo maths on them, M1 Parquet candle slices, background jobs.

Hard guardrail: 2025-01-01 onward is the sealed holdout. Every date a request names and every file this module
opens is checked against SEAL; a sealed year file is never opened (not even for its row count).
"""
import importlib
import json
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np

from ..features import trading_day_ids

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "research" / "data"
TRADES = ROOT / "research" / "out" / "trades"
SEAL = datetime(2025, 1, 1, tzinfo=UTC)
SEAL_TS = int(SEAL.timestamp())
FIRST_YEAR = 2020
# USD exposure of a long position: +1 long USD, -1 short USD, 0 not an FX/USD-quoted pair bet.
USD_LONG = {"XAUUSD": -1, "EURUSD": -1, "GBPUSD": -1, "USDJPY": 1, "USATECHIDXUSD": 0, "LIGHTCMDUSD": 0}


class Sealed(ValueError):
    """A request touched the 2025-2026 holdout."""


def _ts(w) -> int:
    if isinstance(w, datetime):
        return int(w.timestamp())
    if isinstance(w, date):
        return int(datetime.combine(w, time(), UTC).timestamp())
    return int(w)


def check_open(*when) -> None:
    """Raise Sealed if any date / datetime / epoch second is on or after 2025-01-01 UTC."""
    if any(w is not None and _ts(w) >= SEAL_TS for w in when):
        raise Sealed("2025-2026 is the sealed holdout: refused")


def year_file(symbol: str, year: int) -> Path:
    if year >= SEAL.year:
        raise Sealed(f"{symbol} {year} is the sealed holdout: refused")
    return DATA / f"{symbol.lower()}_m1_{year}.parquet"


def research(name: str):
    """A research/ module (prop_sim, pairs_trading_screen, topdown_structure_gp), research/ on sys.path."""
    p = str(ROOT / "research")
    if p not in sys.path:
        sys.path.insert(0, p)
    return importlib.import_module(name)


# ---- trade artifacts ---------------------------------------------------------------------------
def strategies(trades_dir: Path = TRADES) -> list[dict]:
    return sorted((json.loads(p.read_text()) for p in Path(trades_dir).glob("*.json")), key=lambda m: m["key"])


def trades(key: str, trades_dir: Path = TRADES) -> dict:
    """Columns of one artifact as numpy arrays (+ meta). Refuses keys outside the folder and sealed rows."""
    import pandas as pd                                                       # noqa: PLC0415
    d = Path(trades_dir)
    p = (d / f"{key}.csv").resolve()
    if p.parent != d.resolve() or not p.exists():
        raise KeyError(key)
    df = pd.read_csv(p)
    if len(df) and df["t_in"].max() >= SEAL_TS:
        raise Sealed(f"{key} holds 2025+ trades: refused")
    out = {c: df[c].to_numpy() for c in df.columns}
    out["meta"] = json.loads((d / f"{key}.json").read_text())
    return out


def _window(t: dict, start: date | None, end: date | None) -> np.ndarray:
    m = np.ones(len(t["t_in"]), bool)
    if start:
        m &= t["t_in"] >= _ts(start)
    if end:
        m &= t["t_in"] < _ts(end) + 86400
    return m


def portfolio(risk: dict[str, float], cost_mult: float = 1.0, start: date | None = None, end: date | None = None,
              mc_iters: int = 10_000, trades_dir: Path = TRADES, seed: int = 7, ruin_pct: float = 8.0) -> dict:
    """risk: {key: risk per trade in % of equity}. Fixed-fractional book of the chosen trade streams, positions may
    overlap, P&L booked at exit, no daily cap (raw exposure). Cost stress: r - (cost_mult - 1) * cost_r per trade
    (an approximation: wider spreads also move stop triggers; the screens' own 1.5x rows are exact)."""
    check_open(start, end)
    rows = []
    per = {}
    for key, rp in risk.items():
        t = trades(key, trades_dir)
        m = _window(t, start, end)
        r = t["r"][m] - (cost_mult - 1.0) * t["cost_r"][m]
        per[key] = {"label": t["meta"]["label"], "symbol": t["meta"]["symbol"], **_split(r, t["side"][m], t["t_in"][m])}
        rows += [(o, i, rr * rp / 100, key, s) for o, i, rr, s in zip(t["t_out"][m], t["t_in"][m], r, t["side"][m])]
    if not rows:
        return {"error": "no trades in the selection"}
    rows.sort()
    t_out = np.array([x[0] for x in rows], dtype=np.int64)
    ret = np.array([x[2] for x in rows])
    eq = np.cumprod(1 + ret)
    curve = np.r_[1.0, eq]
    dd = 1 - curve / np.maximum.accumulate(curve)
    day = trading_day_ids(t_out)                                                 # NY 17:00 days, by exit
    first = np.r_[True, day[1:] != day[:-1]]
    last = np.r_[first[1:], True]
    start_eq = curve[:-1][first]                                                 # equity at each day's start
    worst_day = float((eq / start_eq[np.cumsum(first) - 1] - 1).min())          # realized, intraday
    days = day[first]
    dr = np.zeros(int(days[-1] - days[0] + 1))
    dr[days - days[0]] = eq[last] / start_eq - 1
    weekday = np.array([(date(1970, 1, 2) + timedelta(days=int(d))).weekday() < 5
                        for d in range(days[0], days[-1] + 1)])                  # NY day d = morning of 1970-01-02 + d
    dr = dr[weekday | (dr != 0)]
    years = (t_out[-1] - t_out[0]) / (365.25 * 86400) or 1.0
    tpy = len(ret) / years
    out = {"trades": len(ret), "trades_per_year": tpy, "total_pct": (eq[-1] - 1) * 100, "mdd_pct": dd.max() * 100,
           "worst_day_pct": worst_day * 100, "sharpe": float(dr.mean() / dr.std(ddof=1) * np.sqrt(252)) if dr.std() else 0.0,
           "per_strategy": per, "cost_mult": cost_mult, "risk": risk,
           "equity": _thin([{"time": int(a), "value": round(float(b), 6)} for a, b in zip(t_out, eq)]),
           "underwater": _thin([{"time": int(a), "value": round(-float(b) * 100, 4)} for a, b in zip(t_out, dd[1:])]),
           "monthly": _monthly(t_out, ret)}
    out["mc"] = {**monte_carlo(dr, 252.0, mc_iters, seed=seed, ruin_pct=ruin_pct), "unit": "day", "days": len(dr),
                 "trades": len(ret), "ruin_pct": ruin_pct}
    out["correlation"] = correlation(list(risk), trades_dir, start, end)
    return out


def _thin(points: list[dict]) -> list[dict]:
    """One point per timestamp (the last), as Lightweight Charts needs strictly increasing times."""
    out = {}
    for p in points:
        out[p["time"]] = p
    return list(out.values())


def _split(r, side, t_in) -> dict:
    yr = np.asarray(t_in).astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
    res = {"trades": len(r), "net_R": float(r.mean()) if len(r) else None,
           "t": float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))) if len(r) > 2 and r.std() else None,
           "years": {int(y): float(r[yr == y].mean()) for y in np.unique(yr)}}
    for s, lab in ((1, "long"), (-1, "short")):
        x = r[side == s]
        res[lab] = {"trades": len(x), "net_R": float(x.mean()) if len(x) else None}
    return res


def _monthly(t_out, ret) -> dict:
    ym = np.asarray(t_out).astype("datetime64[s]").astype("datetime64[M]").astype(int)
    out: dict[int, list] = {}
    for m in np.unique(ym):
        y, mo = divmod(int(m), 12)
        out.setdefault(1970 + y, [None] * 12)[mo] = float((np.prod(1 + ret[ym == m]) - 1) * 100)
    return {"years": sorted(out), "pct": [out[y] for y in sorted(out)]}


def monte_carlo(ret, trades_per_year: float, iters: int = 10_000, block: int = 0, ruin_pct: float = 8.0,
                seed: int = 7, points: int = 300, n_paths: int = 20) -> dict:
    """Circular moving-block bootstrap (block ~ sqrt(n), as research/monte_carlo.py) of a return series: equity
    quantile bands, every path's max drawdown and Sharpe (x sqrt(periods_per_year)), risk of ruin (a path touching
    -ruin_pct). portfolio() feeds it the book's daily returns (all rules' P&L of a NY day stays together)."""
    r = np.asarray(ret, dtype=np.float64)
    n = len(r)
    if n < 2:
        return {"error": "too few trades"}
    block = block or max(1, int(round(np.sqrt(n))))
    rng = np.random.default_rng(seed)
    nb = -(-n // block)
    idx = ((rng.integers(0, n, (iters, nb))[:, :, None] + np.arange(block)) % n).reshape(iters, -1)[:, :n]
    x = r[idx]
    eq = np.cumprod(1 + x, axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    mdd = (1 - eq / peak).max(1) * 100
    low = np.minimum(eq.min(1), 1.0)
    sd = x.std(1)
    sharpe = np.where(sd > 0, x.mean(1) / np.where(sd > 0, sd, 1) * np.sqrt(trades_per_year), 0.0)
    step = np.unique(np.linspace(0, n - 1, min(points, n)).astype(int))
    q = np.percentile(eq[:, step], [5, 25, 50, 75, 95], axis=0)
    return {"iters": iters, "block": block, "trades": n, "step": (step + 1).tolist(),
            "bands": {f"p{p}": np.round(q[i], 5).tolist() for i, p in enumerate((5, 25, 50, 75, 95))},
            "paths": np.round(eq[:n_paths, step], 5).tolist(),                       # a few raw paths, for texture
            "mdd": np.round(mdd, 3).tolist(), "sharpe": np.round(sharpe, 3).tolist(),
            "mdd95": float(np.percentile(mdd, 95)), "mdd50": float(np.percentile(mdd, 50)),
            "ror": float((low <= 1 - ruin_pct / 100).mean()), "sharpe_p5": float(np.percentile(sharpe, 5)),
            "sharpe_p50": float(np.percentile(sharpe, 50)), "final_p50_pct": float((np.median(eq[:, -1]) - 1) * 100)}


def correlation(keys: list[str], trades_dir: Path = TRADES, start=None, end=None) -> dict:
    """Daily-R correlation (NY days, 0 on days without a trade) and, per pair, how often both held positions at
    the same time and, of those overlaps, the share on the same side: the same USD side when both are FX / gold,
    else the same direction (e.g. NAS100 + NAS100 or NAS100 + XAUUSD)."""
    ts = {k: trades(k, trades_dir) for k in keys}
    for k, t in ts.items():
        m = _window(t, start, end)
        ts[k] = {c: v[m] for c, v in t.items() if c != "meta"} | {"meta": t["meta"]}
    days = np.unique(np.concatenate([trading_day_ids(t["t_in"]) for t in ts.values()])) if ts else np.array([])
    daily = {}
    for k, t in ts.items():
        d = trading_day_ids(t["t_in"])
        v = np.zeros(len(days))
        np.add.at(v, np.searchsorted(days, d), t["r"])
        daily[k] = v
    n = len(keys)
    corr, overlap, same_usd = [[None] * n for _ in range(n)], [[0] * n for _ in range(n)], [[None] * n for _ in range(n)]
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            if len(days) > 2 and daily[a].std() and daily[b].std():
                corr[i][j] = float(np.corrcoef(daily[a], daily[b])[0, 1])
            if i == j:
                continue
            ta, tb = ts[a], ts[b]
            o = np.searchsorted(tb["t_in"], ta["t_out"])                         # candidates: tb entered before ta exit
            hits, same = 0, 0
            ua, ub = USD_LONG.get(ta["meta"]["symbol"], 0), USD_LONG.get(tb["meta"]["symbol"], 0)
            k = ua * ub if ua and ub else 1                                   # USD side for FX/gold, else direction
            for x in range(len(ta["t_in"])):
                lo = np.searchsorted(tb["t_out"], ta["t_in"][x], side="right")   # tb exits after ta entry
                for y in range(lo, o[x]):
                    if tb["t_in"][y] < ta["t_out"][x] and tb["t_out"][y] > ta["t_in"][x]:
                        hits += 1
                        same += k * ta["side"][x] * tb["side"][y] > 0
            overlap[i][j] = hits
            same_usd[i][j] = same / hits if hits else None
    return {"keys": keys, "labels": [ts[k]["meta"]["label"] for k in keys], "corr": corr, "overlap": overlap,
            "same_usd_share": same_usd}


# ---- candles -------------------------------------------------------------------------------------
def candles(symbol: str, start_ts: int, end_ts: int, tf: int = 5, data: Path = DATA) -> list[dict]:
    """Mid (bid if bid-only) OHLC bars of tf minutes from the M1 year files, [start_ts, end_ts)."""
    import polars as pl                                                       # noqa: PLC0415
    if tf not in (1, 5, 15, 60):
        raise ValueError("tf must be 1, 5, 15 or 60")
    if end_ts - start_ts > 14 * 86400 or end_ts <= start_ts:
        raise ValueError("window must be (0, 14 days]")
    check_open(start_ts, end_ts - 1)
    y0, y1 = (datetime.fromtimestamp(x, UTC).year for x in (start_ts, end_ts - 1))
    paths = [Path(data) / year_file(symbol, y).name for y in range(y0, y1 + 1)]
    paths = [p for p in paths if p.exists()]
    if not paths:
        raise FileNotFoundError(f"no {symbol} M1 Parquet for {y0}-{y1}")
    lo, hi = datetime.fromtimestamp(start_ts, UTC), datetime.fromtimestamp(end_ts, UTC)
    m1 = pl.scan_parquet(paths).filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)).collect()
    if m1.height == 0:
        return []
    has_ask = m1["ask_c"].null_count() == 0
    px = {x: ((pl.col(f"bid_{x}") + pl.col(f"ask_{x}")) / 2) if has_ask else pl.col(f"bid_{x}") for x in "ohlc"}
    b = (m1.with_columns(**{x: e for x, e in px.items()}).sort("ts")
         .group_by_dynamic("ts", every=f"{tf}m").agg(pl.col("o").first(), pl.col("h").max(), pl.col("l").min(),
                                                     pl.col("c").last()))
    return [{"time": int(t.timestamp()), "open": o, "high": h, "low": low_, "close": c}
            for t, o, h, low_, c in b.iter_rows()]


# ---- background jobs -------------------------------------------------------------------------------
class Jobs:
    """Background thread pool for research jobs; the API never blocks on them."""

    def __init__(self, workers: int = 2, keep: int = 50):
        self.pool, self.keep = ThreadPoolExecutor(workers), keep
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()

    def submit(self, kind: str, fn, *args, **kw) -> str:
        jid = uuid.uuid4().hex[:12]
        with self.lock:
            self.jobs[jid] = {"id": jid, "kind": kind, "status": "running",
                              "started": datetime.now(UTC).isoformat(timespec="seconds")}
            for old in list(self.jobs)[:-self.keep]:
                self.jobs.pop(old, None)

        def run():
            try:
                res = fn(*args, **kw)
                upd = {"status": "done", "result": res}
            except Exception as e:                                            # reported to the UI, not raised
                upd = {"status": "error", "error": f"{type(e).__name__}: {e}"}
            with self.lock:
                self.jobs[jid].update(upd, finished=datetime.now(UTC).isoformat(timespec="seconds"))
        self.pool.submit(run)
        return jid

    def get(self, jid: str) -> dict | None:
        with self.lock:
            return self.jobs.get(jid)
