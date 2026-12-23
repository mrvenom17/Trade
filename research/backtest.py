"""Shared research plumbing (adapted from the NIFTY backtester): M1 loading, bar building,
walk-forward windows, metrics, and an account simulator that applies the live gatekeeper's
rules to a trade list.

The account sim models: one position at a time, risk_per_trade_pct (quarter-Kelly scaled when a
probability is given), sizing capped by drawdown headroom at sl_slippage_mult, the daily loss cap
and the tilt lock per trading day (17:00 New York reset), and the overall floor.
It does not model the spread gates: Dukascopy spreads (median ~0.5) are wider than a raw-spread
account's, so max_spread_points would reject everything here. Costs use the Dukascopy spread
instead, which is conservative.
"""
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from msle.config import RiskLimits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research" / "data"


def load_config(path: Path = ROOT / "config" / "research.json") -> dict:
    return json.loads(Path(path).read_text())


def load_m1(paths=None) -> pl.DataFrame:
    paths = sorted(paths or DATA.glob("xauusd_m1_*.parquet"))
    if not paths:
        raise SystemExit(f"no M1 parquet files in {DATA}; run research/dukascopy_ingest.py first")
    return pl.concat([pl.read_parquet(p) for p in paths]).unique("ts").sort("ts")


def m1_arrays(m1: pl.DataFrame, spread_floor: float) -> dict:
    """M1 bid/ask OHLC as numpy, with ask widened so the spread is never below spread_floor."""
    a = {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64)}
    for f in "ohlc":
        bid = m1[f"bid_{f}"].to_numpy().astype(np.float64)
        a[f"bid_{f}"] = bid
        a[f"ask_{f}"] = np.maximum(m1[f"ask_{f}"].to_numpy().astype(np.float64), bid + spread_floor)
    return a


def to_bars(m1: pl.DataFrame, minutes: int) -> dict:
    """Mid-price bars (left-labelled, open time) with mean spread and summed volume."""
    def mid(x):
        return (pl.col(f"bid_{x}") + pl.col(f"ask_{x}")) / 2

    df = (m1.sort("ts").group_by_dynamic("ts", every=f"{minutes}m", closed="left", label="left")
          .agg(o=mid("o").first(), h=mid("h").max(), l=mid("l").min(), c=mid("c").last(),
               spread=pl.col("spread").mean(), volume=pl.col("volume").sum()))
    out = {k: df[k].to_numpy().astype(np.float64) for k in ("o", "h", "l", "c", "spread", "volume")}
    out["ts"] = df["ts"].dt.epoch("s").to_numpy().astype(np.int64)
    return out


def windows(first_ts: int, last_ts: int, train: str = "6mo", test: str = "1mo") -> list[tuple[int, int, int]]:
    """[(train_start, test_start, test_end)] in epoch seconds, rolled forward by `test`.
    The last test window may be partial."""
    def off(t, by):
        return int(pl.Series([datetime.fromtimestamp(t, UTC)]).dt.offset_by(by).dt.epoch("s")[0])

    out, t0 = [], first_ts
    while (te0 := off(t0, train)) < last_ts:
        out.append((t0, te0, off(te0, test)))
        t0 = off(t0, test)
    return out


# ---- metrics -------------------------------------------------------------------------------
def sharpe(pnl, periods: float = 252.0) -> float:
    pnl = np.asarray(pnl, dtype=np.float64)
    return float(pnl.mean() / pnl.std() * math.sqrt(periods)) if len(pnl) > 1 and pnl.std() > 0 else 0.0


def max_drawdown_pct(ret) -> float:
    eq = np.cumprod(1 + np.asarray(ret, dtype=np.float64))
    if not len(eq):
        return 0.0
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]          # the starting equity counts as a peak
    return float((1 - eq / peak).max() * 100)


def profit_factor(r) -> float:
    r = np.asarray(r, dtype=np.float64)
    loss = -r[r < 0].sum()
    return float(r[r > 0].sum() / loss) if loss > 0 else float("inf") if (r > 0).any() else 0.0


def auc(y, p) -> float:
    y, p = np.asarray(y, dtype=bool), np.asarray(p, dtype=np.float64)
    npos, nneg = y.sum(), (~y).sum()
    if not npos or not nneg:
        return float("nan")
    ranks = np.empty(len(p))
    ranks[np.argsort(p, kind="mergesort")] = np.arange(1, len(p) + 1)
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def summarize(r_net, ret, day) -> dict:
    """r_net: per-trade net R; ret: per-trade equity return (fraction); day: trading-day id per trade."""
    r_net, ret, day = (np.asarray(x) for x in (r_net, ret, day))
    if not len(r_net):
        return {"trades": 0}
    _, inv = np.unique(day, return_inverse=True)
    daily = np.bincount(inv, weights=ret)
    return {
        "trades": int(len(r_net)), "win_rate": float((r_net > 0).mean()), "ev_r": float(r_net.mean()),
        "pf": profit_factor(r_net), "total_pct": float((np.prod(1 + ret) - 1) * 100),
        "mdd_pct": max_drawdown_pct(ret), "sharpe_daily": sharpe(daily),
    }


# ---- account simulation --------------------------------------------------------------------
def simulate_account(entry_ts, exit_ts, day, r_net, comm_r, prob, L: RiskLimits, kelly_b: float):
    """Walk trades in entry order through the gatekeeper's account rules.
    Returns (taken mask, per-trade equity return for every taken trade)."""
    n = len(entry_ts)
    taken, rets = np.zeros(n, dtype=bool), []
    eq, busy_until, cur_day, baseline, consec = 1.0, -1, None, 1.0, 0
    overall_floor = 1 - L.overall_loss_pct / 100
    for i in np.argsort(entry_ts, kind="stable"):
        if day[i] != cur_day:
            cur_day, baseline, consec = day[i], eq, 0
        floor = max(baseline * (1 - L.daily_loss_pct / 100), overall_floor)
        if (entry_ts[i] < busy_until or eq <= floor or consec >= L.max_consecutive_losses):
            continue
        risk = L.risk_per_trade_pct / 100
        p = prob[i]
        if L.kelly_fraction > 0 and np.isfinite(p):
            f = p - (1 - p) / kelly_b
            if f <= 0:
                continue
            risk = min(risk, L.kelly_fraction * f)
        risk = min(risk, (eq - floor) / eq / L.sl_slippage_mult)
        # gatekeeper sizes so a full stop including commission costs exactly `risk`
        ret = risk * r_net[i] / (1 + comm_r[i])
        eq *= 1 + ret
        rets.append(ret)
        taken[i] = True
        busy_until = exit_ts[i]
        consec = consec + 1 if r_net[i] < 0 else 0
        if eq <= overall_floor:
            break
    return taken, np.array(rets)
