"""
Walk-forward backtest of the MSLE v3 desk on 1-minute futures bars (polars + numba).

Input: CSV or Parquet with timestamp, open, high, low, close, volume for a *continuous
front-month* NIFTY / BANKNIFTY future (the spot index has no volume). timestamp is epoch
s/ms or a datetime string (naive = IST).

Per window (default 6 months train → 1 month test, rolled by the test length):
  HAR + OU fitted on train · Kalman warmed through train and kept learning online in test
  · risk aversion γ chosen by train Sharpe · test traded with that γ.
Execution: decide at bar t's close, act in bar t+1. Taker fills at open[t+1] and pays
half-spread + 1 tick; maker rests at close[t] ∓ half-spread and fills only if bar t+1
trades through it. Costs are engine.leg_cost (brokerage+GST, exchange, SEBI, STT on
sells, stamp duty on buys) plus square-root impact k·σ·P·√(Q/V)·Q.
CVD uses bulk-volume classification here (1-minute bars have no ticks); live uses Lee-Ready.

    python scripts/backtest.py --data data/nifty_fut_1min.parquet
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from engine import (HOLD, MAKER, SESSION_CLOSE_MIN, SESSION_OPEN_MIN, TAKER, _rstd,  # noqa: E402
                    build_features, bvc_delta, frac_left, friction_gate, garman_klass, har_design, har_fit, har_forecast,
                    kalman_run, leg_cost, njit, ou_fit, target_lots, var_lots)


def load(path):
    df = pl.read_parquet(path) if str(path).endswith(".parquet") else pl.read_csv(path)
    df = df.rename({c: c.lower() for c in df.columns})
    ts = df["timestamp"]
    if ts.dtype.is_integer():
        ts = pl.from_epoch(ts, time_unit="ms" if ts.max() > 1e11 else "s")
        ts = ts.dt.replace_time_zone("UTC").dt.convert_time_zone("Asia/Kolkata")
    else:
        ts = ts.str.to_datetime() if ts.dtype == pl.String else ts
        ts = ts.dt.convert_time_zone("Asia/Kolkata") if ts.dtype.time_zone else ts.dt.replace_time_zone("Asia/Kolkata")
    minute = pl.col("ts").dt.hour().cast(pl.Int32) * 60 + pl.col("ts").dt.minute().cast(pl.Int32)
    tp = (pl.col("high") + pl.col("low") + pl.col("close")) / 3
    return (
        df.with_columns(ts=ts).sort("ts")
        .filter((pl.col("low") > 0) & (pl.col("high") >= pl.col("low")))
        .with_columns(minute=minute, day=pl.col("ts").dt.date().cast(pl.Int32))
        .filter(pl.col("minute").is_between(SESSION_OPEN_MIN, SESSION_CLOSE_MIN - 1))
        .with_columns(
            vwap=((tp * pl.col("volume")).cum_sum() / pl.col("volume").cum_sum()).over("day"),
            ret1=(pl.col("close") / pl.col("close").shift(1)).log().over("day").fill_null(0.0),
        )
        .with_columns(vwap=pl.when(pl.col("vwap").is_finite()).then("vwap").otherwise("close"))
        .with_columns(d=(pl.col("close") / pl.col("vwap")).log())
    )


def arrays(df, kappa):
    A = {k: df[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close", "volume", "ret1", "d")}
    A["frac"] = frac_left(df["minute"].to_numpy() + 1, kappa)     # decision at the bar's close
    A["day"] = df["day"].to_numpy()
    A["gk"] = garman_klass(A["open"], A["high"], A["low"], A["close"])
    A["Xh"] = har_design(A["gk"])
    A["cvd"] = bvc_delta(A["volume"], A["ret1"], _rstd(A["ret1"], 22))
    with np.errstate(invalid="ignore", divide="ignore"):
        vr = np.sqrt(A["gk"] / A["Xh"][:, 3])
    A["vr"] = np.where(np.isfinite(vr), vr, 1.0)
    return A


@njit(cache=True)
def simulate(o, h, l, c, v, day, alpha, s2, vr, fl, lot, spread, gamma, capital, max_lots, var_limit,
             H, max_dd, size_mult, impact_k):
    """Path-dependent execution loop (same gate / sizing functions as the live engine)."""
    n = c.shape[0]
    eq = np.zeros(n)
    pos, trades, max_pos = 0, 0, 0
    cash, costs, hwm = 0.0, 0.0, 0.0
    killed = False
    for t in range(n):
        if t == 0 or day[t] != day[t - 1]:          # new session: drawdown switch re-armed
            killed, hwm = False, cash + pos * c[t]
        e = cash + pos * c[t]
        eq[t] = e
        if e > hwm:
            hwm = e
        elif hwm - e > max_dd:
            killed = True
        if t + 1 >= n or day[t + 1] != day[t]:
            continue
        a, s2h = alpha[t], H * s2[t]
        forced = killed or fl[t] <= 0
        target = 0
        if not forced and np.isfinite(a) and np.isfinite(s2h):
            cap = min(max_lots, var_lots(var_limit, s2h, c[t], lot))
            target = target_lots(a, s2h, gamma, capital, c[t], lot, fl[t], cap) * size_mult * lot
        delta = target - pos
        if delta == 0:
            continue
        if abs(target) < abs(pos) and target * pos >= 0:
            mode = TAKER if forced else MAKER
        else:
            mode = friction_gate(a, c[t], abs(delta), spread, vr[t])
            if mode == HOLD:
                continue
        qty, sgn = abs(delta), (1 if delta > 0 else -1)
        if mode == TAKER:
            px = o[t + 1]
        else:
            px = c[t] - sgn * 0.5 * spread
            if (sgn > 0 and l[t + 1] >= px) or (sgn < 0 and h[t + 1] <= px):
                continue                              # passive order not traded through
        fee = leg_cost(px, qty, sgn < 0, mode == TAKER, spread)
        if impact_k > 0 and v[t + 1] > 0:
            fee += impact_k * math.sqrt(s2[t]) * px * math.sqrt(qty / v[t + 1]) * qty
        cash -= sgn * qty * px + fee
        costs += fee
        pos += delta
        trades += 1
        max_pos = max(max_pos, abs(pos) // lot)
    return eq, trades, costs, max_pos


def daily_pnl(eq, day):
    ends = np.flatnonzero(np.append(day[1:] != day[:-1], True))
    return np.diff(np.concatenate([[0.0], eq[ends]]))


def sharpe(pnl):
    return float(pnl.mean() / pnl.std() * math.sqrt(252)) if len(pnl) > 1 and pnl.std() > 0 else 0.0


def max_drawdown(pnl):
    cum = np.cumsum(pnl)
    return float((np.maximum.accumulate(np.maximum(cum, 0)) - cum).max()) if len(cum) else 0.0


def windows(ts, train, test):
    """[(train_start_idx, test_start_idx, test_end_idx)] rolled by `test`."""
    ep = ts.dt.epoch("us").to_numpy()
    out, t0 = [], ts[0]
    while True:
        b = pl.Series([t0]).dt.offset_by(train)
        tr_end, te_end = b[0], b.dt.offset_by(test)[0]
        i0, i1, i2 = np.searchsorted(ep, [pl.Series([x]).dt.epoch("us")[0] for x in (t0, tr_end, te_end)])
        if i1 >= len(ep):
            return out
        out.append((int(i0), int(i1), int(i2)))
        t0 = pl.Series([t0]).dt.offset_by(test)[0]


class Window:
    def __init__(self, A, i0, i1, i2, args):
        H = args.horizon
        self.i0, self.i1, self.i2 = i0, i1, i2
        seg = slice(i0, i2)
        s2 = har_forecast(A["Xh"][seg], har_fit(A["gk"][i0:i1]))
        _, sig_ou = ou_fit(A["d"][i0:i1], A["day"][i0:i1])
        X = build_features(A["cvd"][seg], A["d"][seg], sig_ou)
        c, day, n = A["close"][seg], A["day"][seg], i2 - i0
        Xlag, y, r = np.full_like(X, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        Xlag[H:], y[H:], r[H:] = X[:-H], np.log(c[H:] / c[:-H]), H * s2[:-H]
        ok = np.zeros(n, np.bool_)
        ok[H:] = day[H:] == day[:-H]
        ok &= np.isfinite(Xlag).all(1) & np.isfinite(y) & (r > 0)
        self.alpha = kalman_run(np.ascontiguousarray(X), np.ascontiguousarray(Xlag), y, ok, r, args.kalman_q,
                                np.zeros(2), np.eye(2) * 1e-7)
        self.s2, self.A, self.args = s2, A, args

    def run(self, lo, hi, gamma, size_mult=1):
        """Simulate bars [lo, hi) (absolute indices) → (daily pnl, trades, costs, peak lots)."""
        A, a, s, e = self.A, self.args, slice(lo, hi), slice(lo - self.i0, hi - self.i0)
        eq, trades, costs, peak = simulate(
            A["open"][s], A["high"][s], A["low"][s], A["close"][s], A["volume"][s], A["day"][s],
            self.alpha[e], self.s2[e], A["vr"][s], A["frac"][s], a.lot, a.spread, gamma, a.capital, a.max_lots,
            a.var_limit, a.horizon, a.max_dd, size_mult, a.impact_k)
        return daily_pnl(eq, A["day"][s]), trades, costs, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", required=True)
    ap.add_argument("--train", default="6mo")
    ap.add_argument("--test", default="1mo")
    ap.add_argument("--lot", type=int, default=65, help="contract lot size (verify current NSE lot)")
    ap.add_argument("--spread", type=float, default=0.10, help="assumed quoted spread, index points")
    ap.add_argument("--capital", type=float, default=5e6)
    ap.add_argument("--max-lots", type=int, default=10)
    ap.add_argument("--var-limit", type=float, default=50_000)
    ap.add_argument("--max-dd", type=float, default=25_000)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--kalman-q", type=float, default=1e-4)
    ap.add_argument("--decay-kappa", type=float, default=0.0, help="sinh decay rate per minute (0 = linear)")
    ap.add_argument("--impact-k", type=float, default=1.0)
    ap.add_argument("--gammas", default="10,25,50,100,250")
    args = ap.parse_args()
    gammas = [float(g) for g in args.gammas.split(",")]

    df = load(args.data)
    A = arrays(df, args.decay_kappa)
    wins = windows(df["ts"], args.train, args.test)
    if not wins:
        sys.exit("not enough data for one train+test window")
    print(f"{len(df):,} bars, {df['day'].n_unique()} sessions, {len(wins)} walk-forward windows\n")

    rows, oos, chosen = [], [], []
    for i0, i1, i2 in wins:
        w = Window(A, i0, i1, i2, args)
        best = max(gammas, key=lambda g: (sharpe(w.run(i0, i1, g)[0]), g))   # ties → more risk-averse
        pnl, trades, costs, peak = w.run(i1, i2, best)
        oos.append(pnl)
        chosen.append((w, best))
        rows.append(dict(test_start=df["ts"][i1].date(), gamma=best, days=len(pnl), trades=trades,
                         pnl=round(pnl.sum()), costs=round(costs), sharpe=round(sharpe(pnl), 2), peak_lots=peak))
    print(pl.DataFrame(rows))

    pnl = np.concatenate(oos)
    base = sharpe(pnl)
    print(f"\nwalk-forward OOS: Sharpe {base:.2f} | P&L ₹{pnl.sum():,.0f} | max drawdown ₹{max_drawdown(pnl):,.0f} "
          f"({max_drawdown(pnl) / args.capital:.1%} of capital) | {len(pnl)} sessions")

    print("\ncapacity (positions scaled, square-root impact k=%.2f):" % args.impact_k)
    cap_rows, capacity = [], None
    for mult in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        res = [w.run(w.i1, w.i2, g, mult) for w, g in chosen]
        s = sharpe(np.concatenate([r[0] for r in res]))
        peak = max(r[3] for r in res)
        cap_rows.append(dict(size_mult=mult, peak_lots=peak, sharpe=round(s, 2)))
        if capacity is None and base > 0 and s <= 0.5 * base:
            capacity = (mult, peak)
    print(pl.DataFrame(cap_rows))
    if base <= 0:
        print("base Sharpe ≤ 0 — capacity is not meaningful")
    elif capacity:
        print(f"Sharpe halves at size ×{capacity[0]} (peak {capacity[1]} lots)")
    else:
        print("Sharpe never halved within ×256")


if __name__ == "__main__":
    main()
