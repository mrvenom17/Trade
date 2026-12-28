"""Pairs trading / statistical arbitrage screen on M1 BID/ASK, 2020-2024 (2025+ refused). Strictly causal.

    PYTHONPATH=python:research python research/pairs_trading_screen.py [--pair XAUUSD/EURUSD] [--timeframe 15m]
        [--lookback 96] [--entry-z 2] [--exit-z 0.5] [--stop-z 3.5] [--adf-p 0.10 | --no-adf] [--max-hold 0]
        [--flat-et 16:00] [--no-export]

Spread s_t = ln(P_A) - beta_t ln(P_B). Bars: aligned M1 (minutes both legs traded) resampled to 5m / 15m / 1H.
At each bar close t (mid closes), over the last `lookback` bars ending at t: OLS ln A on ln B gives beta_t; the
residual e = s - mean(s) gives z_t = e_t / std(e). Optional Engle-Granger gate: ADF(1 lag, no constant) t-stat of
the window's residuals must be below the MacKinnon (2010) critical value for p = adf_pvalue_max (N=2, constant).
Signals at bar close, filled at the next bar's first M1 open (each leg at its own side: buy at ask, sell at bid):
  short spread (sell A, buy |beta| B notional per $1 of A) when z > +entry_z, long spread when z < -entry_z;
  exit when side*z >= -exit_z (mean reversion), stop when side*z <= -stop_z, time stop after max_hold_bars,
  optional flat time (ET, `flat_et`: exit at the first bar close at or after it, no entries until 18:00 ET) and
  a Friday 16:00 ET weekend flat (on by default). An entry whose next bar opens > 30 min later is skipped.
Units: per $1 notional of leg A. 1R = (stop_z - entry_z) x std(e) at the signal (log-spread units ~ return on A
notional). Costs: both legs' bid/ask at entry and exit + each leg's commission (five_market COMM, round trip).
Per trade: combined and per-leg worst floating loss (M1 bid low / ask high of each leg, same minute) in R, so a
prop simulator with per-asset caps sees each leg's own risk.
XAUUSD / EURUSD history on disk is bid-only: their ask = bid + the FundingPips fixed spread (five_market FIXED_SPREAD),
i.e. modelled, not real, spreads. Other pairs register as WAITING DATA until both legs' BID+ASK 2020-2024 exist.
"""
import argparse
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from numba import njit

import five_market_atr_screen as fm
import screen_kit as sk

PAIRS = [("XAUUSD", "EURUSD"), ("EURUSD", "USDJPY"), ("USATECHIDXUSD", "USA500IDXUSD"), ("EURUSD", "GBPUSD"),
         ("XAUUSD", "XAGUSD")]
TF = {"5m": 5, "15m": 15, "1H": 60}
DEFAULTS = {"timeframe": "15m", "lookback_bars": 96, "use_adf": True, "adf_pvalue_max": 0.10, "entry_z": 2.0,
            "exit_z": 0.5, "stop_z": 3.5, "max_hold_bars": 0, "flat_et": None, "weekend_flat": True}
COMM_FX = 0.5e-4                                  # $5 / 100k round trip, as EURUSD in five_market
SEAL = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp())
# MacKinnon (2010) Engle-Granger critical values, N=2, constant: (tau_inf, b1, b2) -> c(T) = tau + b1/T + b2/T^2
EG = {0.01: (-3.89644, -10.9519, -22.527), 0.05: (-3.33613, -6.1101, -6.823), 0.10: (-3.04445, -4.2412, -2.720)}


def key_of(a, b, params) -> str:
    diff = {k: v for k, v in params.items() if DEFAULTS.get(k) != v}
    base = sk.slug("pairs", f"{a}_{b}")
    return base + ("__" + sk.slug(*[f"{k}_{v}" for k, v in sorted(diff.items())]) if diff else "")


def load(sym) -> dict | str:
    """M1 arrays, or why not (missing years / bid-only)."""
    try:
        a = fm.load(sym)
    except SystemExit as e:                        # bid-only file for a symbol without a modelled spread
        return str(e)
    return f"missing {', '.join(a['missing'])}" if "missing" in a else a


def status() -> list[dict]:
    out = []
    for a, b in PAIRS:
        why = [f"{s}: {r}" for s in (a, b) for r in [_peek(s)] if r]
        out.append({"pair": f"{a}/{b}", "status": "WAITING DATA" if why else "READY", "why": "; ".join(why)})
    return out


def _peek(sym) -> str:
    """'' if the 2020-2024 files exist (cheap check, no load)."""
    miss = [y for y in fm.YEARS if not (fm.DATA / f"{sym.lower()}_m1_{y}.parquet").exists()]
    return f"missing {miss[0]}-{miss[-1]}" if miss else ""


def align(a, b) -> tuple[dict, dict]:
    ts, ia, ib = np.intersect1d(a["ts"], b["ts"], assume_unique=True, return_indices=True)
    pick = lambda d, i: {k: (v[i] if isinstance(v, np.ndarray) and len(v) == len(d["ts"]) else v) for k, v in d.items()}  # noqa: E731
    return pick(a, ia), pick(b, ib)


def bars(ts, tf_min) -> tuple[np.ndarray, np.ndarray]:
    """First and last M1 index of each tf bar (UTC-aligned buckets)."""
    bucket = ts // (tf_min * 60)
    first = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    last = np.r_[first[1:] - 1, len(ts) - 1]
    return first, last


@njit(cache=True)
def rolling(y, x, L):
    """Causal rolling OLS y ~ x over the L bars ending at i: beta, z of the last residual, residual std, and the
    ADF(1 lag, no constant) t-stat of the window's residuals. NaN until L bars exist."""
    n = len(y)
    beta, z, sd, adf = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(L - 1, n):
        ys, xs = y[i - L + 1:i + 1], x[i - L + 1:i + 1]
        mx, my = xs.mean(), ys.mean()
        vx = ((xs - mx) ** 2).sum()
        if vx <= 0:
            continue
        b = ((xs - mx) * (ys - my)).sum() / vx
        e = ys - my - b * (xs - mx)
        s = np.sqrt((e ** 2).sum() / (L - 1))
        if s <= 0:
            continue
        beta[i], sd[i], z[i] = b, s, e[-1] / s
        de = e[1:] - e[:-1]
        Y, X1, X2 = de[1:], e[1:-1], de[:-1]                   # de_t = rho e_{t-1} + phi de_{t-1}
        a11, a12, a22 = (X1 * X1).sum(), (X1 * X2).sum(), (X2 * X2).sum()
        det = a11 * a22 - a12 * a12
        if det <= 0:
            continue
        c1, c2 = (X1 * Y).sum(), (X2 * Y).sum()
        rho, phi = (a22 * c1 - a12 * c2) / det, (a11 * c2 - a12 * c1) / det
        res = Y - rho * X1 - phi * X2
        s2 = (res ** 2).sum() / (len(Y) - 2)
        adf[i] = rho / np.sqrt(s2 * a22 / det)
    return beta, z, sd, adf


def adf_crit(p, T) -> float:
    """EG critical value at significance p (linear in p between the 1 / 5 / 10% points, extrapolated past 10%)."""
    c = {k: t + b1 / T + b2 / T ** 2 for k, (t, b1, b2) in EG.items()}
    ps = sorted(c)
    if p <= ps[0]:
        return c[ps[0]]
    for lo, hi in zip(ps, ps[1:]):
        if p <= hi:
            return c[lo] + (c[hi] - c[lo]) * (p - lo) / (hi - lo)
    return c[0.05] + (c[0.10] - c[0.05]) * (p - 0.05) / 0.05


def comm_frac(sym, px) -> np.ndarray:
    """Round-trip commission as a fraction of notional."""
    if sym == "USDJPY":
        return np.full(np.shape(px), fm.COMM_JPY)
    return fm.COMM.get(sym, COMM_FX if len(sym) == 6 and sym.isalpha() else 0.0) / np.asarray(px)


def signals(close_t, wd, mins, beta, z, sd, adf, ok_next, p) -> list[tuple]:
    """Bar-close state machine. Returns (i_entry_signal, i_exit_signal, side, why) on bar indices; the trade is
    filled at bar i+1's first M1 open for both. why: 0 time / flat, 1 z stop, 2 mean reversion."""
    crit = adf_crit(p["adf_pvalue_max"], p["lookback_bars"])
    flat = sk.hhmm(p["flat_et"]) if p["flat_et"] else None
    out, pos, i0, side = [], 0, -1, 0
    n = len(z)
    for i in range(n - 1):
        if not np.isfinite(z[i]):
            continue
        m, d = mins[i], wd[i]
        late = flat is not None and flat <= m < 18 * 60
        weekend = p["weekend_flat"] and d == 4 and m >= 16 * 60
        if pos:
            why = None
            if side * z[i] <= -p["stop_z"]:
                why = 1
            elif side * z[i] >= -p["exit_z"]:
                why = 2
            elif (p["max_hold_bars"] and i - i0 >= p["max_hold_bars"]) or late or weekend:
                why = 0
            if why is not None:
                out.append((i0, i, side, why))
                pos = 0
            continue
        if late or weekend or not ok_next[i] or abs(z[i]) <= p["entry_z"] or abs(z[i]) >= p["stop_z"]:
            continue
        if p["use_adf"] and not adf[i] <= crit:
            continue
        pos, i0, side = 1, i, (-1 if z[i] > 0 else 1)
    return out


def simulate(A, B, a, b, p, comm_mult=1.0) -> dict:
    """Trades of pair A/B on aligned M1 dicts a, b with params p."""
    tf = TF[p["timeframe"]]
    first, last = bars(a["ts"], tf)
    mid = lambda d, x, j: (d[f"bid_{x}"][j] + d[f"ask_{x}"][j]) / 2      # noqa: E731
    la, lb = np.log(mid(a, "c", last)), np.log(mid(b, "c", last))
    beta, z, sd, adf = rolling(la, lb, int(p["lookback_bars"]))
    close_t = a["ts"][last] + 60
    nxt = np.r_[a["ts"][first[1:]], np.iinfo(np.int64).max]
    ok_next = nxt - close_t <= 1800
    ev = signals(close_t, sk.et_weekday(a["ts"][last]), sk.et_minute(close_t), beta, z, sd, adf, ok_next, p)
    rows = []
    k_r = p["stop_z"] - p["entry_z"]
    for i0, i1, d, why in ev:
        if i1 + 1 >= len(first):
            continue
        j0, j1 = first[i0 + 1], first[i1 + 1]                  # fill minutes (entry, exit)
        bt = beta[i0]
        sb, nb = -d * np.sign(bt), abs(bt)                     # leg B side and notional per $1 of A
        R = k_r * sd[i0]
        px = lambda d_, s, x, j: d_["ask_" + x][j] if s > 0 else d_["bid_" + x][j]    # noqa: E731
        ea, eb = px(a, d, "o", j0), px(b, sb, "o", j0)
        xa, xb = px(a, -d, "o", j1), px(b, -sb, "o", j1)
        ma0, mb0, ma1, mb1 = mid(a, "o", j0), mid(b, "o", j0), mid(a, "o", j1), mid(b, "o", j1)
        comm = comm_mult * (comm_frac(A, ea) + nb * comm_frac(B, eb))
        net = d * (xa / ea - 1) + sb * nb * (xb / eb - 1) - comm
        gross = d * (ma1 / ma0 - 1) + sb * nb * (mb1 / mb0 - 1)
        sl = slice(j0, max(j1, j0 + 1))                        # minutes held (exit minute excluded: filled at its open)
        wa = d * (((a["bid_l"] if d > 0 else a["ask_h"])[sl]) / ea - 1)
        wb = sb * nb * (((b["bid_l"] if sb > 0 else b["ask_h"])[sl]) / eb - 1)
        rows.append({"t_in": a["ts"][j0], "t_out": a["ts"][j1], "side": d, "entry": ea, "stop": np.nan, "exit": xa,
                     "r": net / R, "r_gross": gross / R, "cost_r": (gross - net) / R, "R": R, "why": why,
                     "entry_b": eb, "exit_b": xb, "side_b": int(sb), "beta": bt, "notional_b": nb, "z_entry": z[i0],
                     "adf_t": adf[i0], "bars_held": i1 - i0, "mae_r": max(0.0, -(wa + wb).min()) / R,
                     "mae_a_r": max(0.0, -wa.min()) / R, "mae_b_r": max(0.0, -wb.min()) / R})
    df = pd.DataFrame(rows)
    if len(df):
        assert df["t_in"].max() < SEAL, "2025+ must stay sealed"
    return {"trades": df, "bars": len(first), "adf_pass": float(np.mean(adf[np.isfinite(adf)] <=
                                                                       adf_crit(p["adf_pvalue_max"], p["lookback_bars"])))}


def random_control(df, rng, draws=500) -> tuple[float, float]:
    """Same entry / exit times, random side: r = sign x r_gross - cost_r. (mean control R, p of >= actual)."""
    sign = rng.choice([-1.0, 1.0], size=(draws, len(df)))
    cm = (sign * df["r_gross"].to_numpy() - df["cost_r"].to_numpy()).mean(1)
    return float(cm.mean()), float((cm >= df["r"].mean()).mean())


def run(A, B, params=None, export=True, data=None, out_dir=None) -> dict:
    """Simulate one pair with params (DEFAULTS overridden), print-free; export the trade file. Returns stats."""
    p = {**DEFAULTS, **sk.typed(params or {}, DEFAULTS)}
    if p["timeframe"] not in TF:
        raise ValueError(f"timeframe must be one of {list(TF)}")
    if not 0 <= p["exit_z"] < p["entry_z"] < p["stop_z"]:
        raise ValueError("need 0 <= exit_z < entry_z < stop_z")
    if not 20 <= int(p["lookback_bars"]) <= 2000:
        raise ValueError("lookback_bars must be in [20, 2000]")
    if unknown := set(p) - set(DEFAULTS):
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    if not 0 < p["adf_pvalue_max"] <= 0.2:
        raise ValueError("adf_pvalue_max must be in (0, 0.2]")
    if p["flat_et"]:
        sk.hhmm(p["flat_et"])
    data = data or {}
    raw = [data.get(s) or load(s) for s in (A, B)]
    if any(isinstance(x, str) for x in raw):
        return {"pair": f"{A}/{B}", "status": "WAITING DATA", "why": "; ".join(x for x in raw if isinstance(x, str))}
    a, b = align(*raw)
    res = simulate(A, B, a, b, p)
    df = res["trades"]
    out = {"pair": f"{A}/{B}", "status": "READY", "params": p, "bars": res["bars"], "adf_pass_share": res["adf_pass"],
           "key": key_of(A, B, p)}
    if len(df) < 3:
        return {**out, "stats": {"trades": len(df)}}
    stressed = simulate(A, B, sk.widen(a, 1.5), sk.widen(b, 1.5), p, comm_mult=1.5)["trades"]
    rng = np.random.default_rng(7)
    ctrl, p_ctrl = random_control(df, rng)
    stats = {**sk.summary(df["r"], df["r_gross"], df["cost_r"], df["t_in"]),
             "net_R_1.5x_exact": float(stressed["r"].mean()) if len(stressed) else np.nan,
             "ctrl_R": ctrl, "p_ctrl": p_ctrl, "mae_r_med": float(df["mae_r"].median()),
             "leg_mae_r_p95": float(np.percentile(np.maximum(df["mae_a_r"], df["mae_b_r"]), 95)),
             "hold_bars_med": float(df["bars_held"].median()),
             **{f"exit_{w}": float((df["why"] == i).mean()) for i, w in enumerate(("time", "stop", "revert"))},
             "long_n": int((df["side"] > 0).sum()), "long_R": float(df["r"][df["side"] > 0].mean()),
             "short_n": int((df["side"] < 0).sum()), "short_R": float(df["r"][df["side"] < 0].mean())}
    corr = sk.daily_corr(df["t_in"].to_numpy(), df["r"].to_numpy(),
                         ["five_market__xauusd__1_xau_ny_mom", "five_market__eurusd__4_eurusd_fade_short"])
    stats["corr_#1"], stats["corr_#4"] = corr.values()
    out["stats"] = stats
    if export:
        cols = ["entry_b", "exit_b", "side_b", "beta", "notional_b", "z_entry", "mae_r", "mae_a_r", "mae_b_r"]
        lab = f"pairs {A}/{B} {p['timeframe']} L{p['lookback_bars']} z{p['entry_z']}/{p['exit_z']}/{p['stop_z']}" + \
              (f" adf<{p['adf_pvalue_max']}" if p["use_adf"] else " no-adf")
        out["file"] = str(sk.export_trades(
            out["key"], lab, f"{A}/{B}", "pairs_trading_screen", t_in=df["t_in"], t_out=df["t_out"], side=df["side"],
            entry=df["entry"], stop=df["stop"], exit=df["exit"], r=df["r"], r_gross=df["r_gross"], cost_r=df["cost_r"],
            R=df["R"], why=df["why"], extra={c: df[c].to_numpy() for c in cols},
            meta={"kind": "pair", "legs": [A, B], "params": p, "R_unit": "return per $1 notional of leg A",
                  "cost_note": "bid-only legs priced at bid + fixed spread" if {A, B} & set(fm.FIXED_SPREAD) else "real bid/ask"},
            out=out_dir))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default="", help="A/B (default: every READY pair)")
    ap.add_argument("--timeframe", default=DEFAULTS["timeframe"], choices=list(TF))
    ap.add_argument("--lookback", type=int, default=DEFAULTS["lookback_bars"])
    ap.add_argument("--entry-z", type=float, default=DEFAULTS["entry_z"])
    ap.add_argument("--exit-z", type=float, default=DEFAULTS["exit_z"])
    ap.add_argument("--stop-z", type=float, default=DEFAULTS["stop_z"])
    ap.add_argument("--adf-p", type=float, default=DEFAULTS["adf_pvalue_max"])
    ap.add_argument("--no-adf", action="store_true")
    ap.add_argument("--max-hold", type=int, default=0, help="time stop in bars (0 = off)")
    ap.add_argument("--flat-et", default=None, help="intraday flat time ET, e.g. 16:00 (default: swing)")
    ap.add_argument("--no-weekend-flat", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()
    params = {"timeframe": args.timeframe, "lookback_bars": args.lookback, "use_adf": not args.no_adf,
              "adf_pvalue_max": args.adf_p, "entry_z": args.entry_z, "exit_z": args.exit_z, "stop_z": args.stop_z,
              "max_hold_bars": args.max_hold, "flat_et": args.flat_et, "weekend_flat": not args.no_weekend_flat}
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.float_format", "{:.3f}".format)
    print("== pair registry ==")
    reg = status()
    print(pd.DataFrame(reg).to_string(index=False))
    todo = [tuple(args.pair.split("/"))] if args.pair else [tuple(r["pair"].split("/")) for r in reg if r["status"] == "READY"]
    rows = []
    for A, B in todo:
        o = run(A, B, params, export=not args.no_export)
        if o["status"] != "READY":
            print(f"{A}/{B}: {o['status']} ({o['why']})")
            continue
        rows.append({"pair": o["pair"], "adf_pass": o["adf_pass_share"], **o["stats"]})
        print(f"{o['pair']}: {o['bars']:,} {params['timeframe']} bars; exported {o.get('file', '(not exported)')}")
    if rows:
        print("\n== pairs, 2020-2024, net of both legs' costs (r per 1R = (stop_z - entry_z) x residual std) ==")
        print(pd.DataFrame(rows).T.to_string(header=False))
    print(json.dumps({"params": params}))


if __name__ == "__main__":
    main()
