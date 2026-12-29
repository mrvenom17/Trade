"""Prop-firm-agnostic account simulator on the screens' exported trade files (research/out/trades), 2020-2024.

    PYTHONPATH=python:research python research/prop_sim.py --preset "Alpha Direct $2.5K" \
        --keys five_market__eurusd__4_eurusd_fade_short,nas100_noise_area__band_vwap_l_s --risk 0.25 [--set k=v ...]

Every rule is a parameter (`rules`, 0 = off); presets only fill them in (PRESETS, starting points: verify every
number against the firm's own rulebook). The engine is the minute engine first written for Alpha Direct
(alpha_direct_sim --matrix), generalised:
  * each trade's 1-lot $ P&L marked on every M1 bar it is open: `close` (bar close) and `worst` (bar low for longs
    at bid, bar high for shorts at ask), plus the export's costs beyond the fills; the last mark = the export's net
    (x cost_stress_mult: r - (k - 1) cost_r). A trade with no stop gets a 1.5R catastrophe stop (Noise-Area).
    Pairs: each leg marked on its own M1 bid/ask, sized in $ notional of leg A (continuous, no lot rounding).
  * days run from daily_reset_utc; days linked by a position held over a reset are simulated as one block
    (lots from the block's start balance; phase / payout checks at block end).
  * lots on the day's start balance: risk_pct (x dec_jan_risk_scale in Dec / Jan) of balance / $ risk of 1 lot,
    floored to lot_step, at most max_lot; below min_lot, min_lot if it risks <= per_asset_safety_cap_usd, else skip.
  * checked on every M1 bar at its worst mark, first breach ends the account: daily loss (measured from the day's
    start balance; the limit is daily_loss_pct of the starting balance, or of the day-start balance with
    daily_loss_base "day_start"; ponytail: a multi-day block uses its first day's start), max drawdown (dd_mode static | trailing_closed_intraday
    (closed-balance high-water mark, updated at each close) | trailing_hwm_intraday (equity marks) |
    trailing_eod_closed (end-of-day balance); trailing_lock_at_start caps the floor at the starting balance),
    per-asset open loss (max_risk_per_asset_pct: losing open positions of the asset + realized losses chained by
    reopen_cooldown_min on the same asset and side).
  * daily_profit_cap_usd: close everything at the first bar close where the day's closed + floating P&L reaches it;
    no new entries that day. max_losses_per_day / stop_after_first_win skip later entries of the day.
  * phases: eval_phases targets (phase1_target_pct, phase2_target_pct) with min_trading_days, a fresh balance per
    phase; then funded: payout-eligible at payout_buffer_pct + payout_min_profit_pct profit with the best day
    <= consistency_best_day_pct of total profit. Payout $ x profit_split_pct = expected payout.
Rolling starts every Monday from the window start (+1 month) to its end - 1 year, plus one never-stopped account.
The never-stopped account compounds, so its breach-day counts take the daily, per-asset and trailing-DD dollar
limits as % of the balance at each block start (as if profits were withdrawn back to the starting balance); a
static floor stays fixed. Rolling starts use the firm's rules as set.
2025+ is refused.
"""
import argparse
import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from msle import copilot as cp

SEAL = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp())
TRADES = Path(__file__).resolve().parent / "out" / "trades"
CAT_R = 1.5
ASSETS = {"XAUUSD": "XAU", "EURUSD": "EUR", "USATECHIDXUSD": "US100", "USDJPY": "JPY", "GBPUSD": "GBP",
          "XAGUSD": "XAG", "USA500IDXUSD": "US500", "LIGHTCMDUSD": "WTI"}
SYMBOLS = {"XAUUSD": {"min_lot": 0.01, "lot_step": 0.01, "contract_size": 100.0, "commission_per_lot": 0.0},
           "EURUSD": {"min_lot": 0.01, "lot_step": 0.01, "contract_size": 100_000.0, "commission_per_lot": 0.0},
           "USATECHIDXUSD": {"min_lot": 0.01, "lot_step": 0.01, "contract_size": 1.0, "commission_per_lot": 0.0},
           "USDJPY": {"min_lot": 0.01, "lot_step": 0.01, "contract_size": 100_000.0, "commission_per_lot": 0.0}}
RULES = {"starting_balance": 10_000.0, "eval_phases": 0, "phase1_target_pct": 0.0, "phase2_target_pct": 0.0,
         "min_trading_days": 0, "payout_buffer_pct": 0.0, "payout_min_profit_pct": 0.0, "profit_split_pct": 100.0,
         "daily_loss_pct": 0.0, "daily_loss_base": "initial", "daily_reset_utc": "22:00", "max_dd_pct": 0.0, "dd_mode": "static",
         "trailing_lock_at_start": False, "max_risk_per_asset_pct": 0.0, "per_asset_safety_cap_usd": 0.0,
         "reopen_cooldown_min": 0, "consistency_best_day_pct": 0.0, "daily_profit_cap_usd": 0.0, "risk_pct": 0.25,
         "cost_stress_mult": 1.0, "max_losses_per_day": 0, "stop_after_first_win": False, "dec_jan_risk_scale": 1.0,
         "max_lot": 100.0, "symbols": SYMBOLS}
DD_MODES = ("static", "trailing_closed_intraday", "trailing_hwm_intraday", "trailing_eod_closed")
LOSS_BASES = ("initial", "day_start")
_VERIFY = "starting point only: verify every number on the firm's current rulebook"
PRESETS = {
    "Personal / No Prop Limits": {"note": "own capital: every prop rule off"},
    "Alpha Direct $2.5K": {"starting_balance": 2500.0, "payout_buffer_pct": 3.0, "payout_min_profit_pct": 1.0,
                           "profit_split_pct": 80.0, "daily_loss_pct": 3.0, "daily_reset_utc": "22:01",
                           "max_dd_pct": 5.0, "dd_mode": "trailing_closed_intraday", "trailing_lock_at_start": True,
                           "max_risk_per_asset_pct": 1.0, "per_asset_safety_cap_usd": 22.0, "reopen_cooldown_min": 10,
                           "consistency_best_day_pct": 15.0, "max_lot": 1.25,
                           "note": "the account's rules as used since 2026-12-28 (split assumed 80%)"},
    "Alpha One 10%": {"starting_balance": 10_000.0, "eval_phases": 1, "phase1_target_pct": 10.0, "min_trading_days": 1,
                      "profit_split_pct": 80.0, "daily_loss_pct": 4.0, "max_dd_pct": 6.0,
                      "dd_mode": "trailing_closed_intraday", "trailing_lock_at_start": True, "note": _VERIFY},
    "FundingPips 2-Step Std": {"starting_balance": 10_000.0, "eval_phases": 2, "phase1_target_pct": 8.0,
                               "phase2_target_pct": 5.0, "profit_split_pct": 80.0, "daily_loss_pct": 5.0,
                               "max_dd_pct": 10.0, "dd_mode": "static", "note": _VERIFY},
    "FundingPips 1-Step Flex": {"starting_balance": 10_000.0, "eval_phases": 1, "phase1_target_pct": 10.0,
                                "profit_split_pct": 80.0, "daily_loss_pct": 3.0, "max_dd_pct": 6.0,
                                "dd_mode": "static", "note": _VERIFY},
    "E8 One 10%": {"starting_balance": 10_000.0, "eval_phases": 1, "phase1_target_pct": 10.0, "profit_split_pct": 80.0,
                   "daily_loss_pct": 4.0, "max_dd_pct": 6.0, "dd_mode": "trailing_eod_closed", "note": _VERIFY},
    "E8 Pro 8%": {"starting_balance": 10_000.0, "eval_phases": 1, "phase1_target_pct": 8.0, "profit_split_pct": 80.0,
                  "daily_loss_pct": 2.5, "max_dd_pct": 8.0, "dd_mode": "static", "daily_profit_cap_usd": 200.0,
                  "payout_min_profit_pct": 1.0, "note": _VERIFY + " (the 2% daily profit cap is modelled as a hard cap)"},
    "Blueberry 1-Step": {"starting_balance": 10_000.0, "eval_phases": 1, "phase1_target_pct": 10.0,
                         "profit_split_pct": 80.0, "daily_loss_pct": 4.0, "max_dd_pct": 6.0,
                         "dd_mode": "trailing_closed_intraday", "trailing_lock_at_start": True, "note": _VERIFY},
}


def rules_of(over=None, preset=None) -> dict:
    """RULES <- preset <- overrides, validated. symbols are merged per symbol."""
    r = {**RULES, "symbols": {k: dict(v) for k, v in SYMBOLS.items()}}
    for src in (PRESETS.get(preset, {}) if preset else {}, over or {}):
        for k, v in src.items():
            if k == "symbols":
                for s, spec in v.items():
                    r["symbols"][s] = {**r["symbols"].get(s, SYMBOLS["EURUSD"]), **spec}
            elif k != "note":
                if k not in RULES:
                    raise ValueError(f"unknown rule {k}")
                r[k] = v
    if r["dd_mode"] not in DD_MODES:
        raise ValueError(f"dd_mode must be one of {DD_MODES}")
    if r["daily_loss_base"] not in LOSS_BASES:
        raise ValueError(f"daily_loss_base must be one of {LOSS_BASES}")
    if r["eval_phases"] not in (0, 1, 2):
        raise ValueError("eval_phases must be 0, 1 or 2")
    if not 0 < r["starting_balance"] <= 1e8 or not 0 < r["risk_pct"] <= 5 or not 0 <= r["cost_stress_mult"] <= 5:
        raise ValueError("starting_balance in (0, 1e8], risk_pct in (0, 5], cost_stress_mult in [0, 5]")
    for k in ("phase1_target_pct", "phase2_target_pct", "payout_buffer_pct", "payout_min_profit_pct", "daily_loss_pct",
              "max_dd_pct", "max_risk_per_asset_pct", "consistency_best_day_pct"):
        if not 0 <= float(r[k]) <= 100:
            raise ValueError(f"{k} must be in [0, 100] (0 = off)")
    if not 0 < r["profit_split_pct"] <= 100 or not 0 < r["dec_jan_risk_scale"] <= 2 or r["max_lot"] <= 0:
        raise ValueError("profit_split_pct in (0, 100], dec_jan_risk_scale in (0, 2], max_lot > 0")
    for k in ("min_trading_days", "reopen_cooldown_min", "max_losses_per_day", "per_asset_safety_cap_usd",
              "daily_profit_cap_usd"):
        if float(r[k]) < 0:
            raise ValueError(f"{k} must be >= 0 (0 = off)")
    for s, spec in r["symbols"].items():
        if min(spec["min_lot"], spec["lot_step"], spec["contract_size"]) <= 0 or spec["commission_per_lot"] < 0:
            raise ValueError(f"{s}: min_lot, lot_step, contract_size > 0, commission_per_lot >= 0")
    h, m = map(int, str(r["daily_reset_utc"]).split(":"))
    r["_reset_s"] = h * 3600 + m * 60
    return r


# ---- paths ---------------------------------------------------------------------------------------------------
def _load(sym, data_dir=None):
    """M1 bid/ask of the 2020-2024 year files present (never a sealed year). Bid-only XAUUSD / EURUSD get the
    screens' fixed spread, as in five_market_atr_screen.load."""
    import five_market_atr_screen as fm                                       # noqa: PLC0415
    import screen_kit as sk                                                   # noqa: PLC0415
    from backtest import load_m1                                              # noqa: PLC0415
    d = Path(data_dir) if data_dir else fm.DATA
    paths = [d / f"{sym.lower()}_m1_{y}.parquet" for y in fm.YEARS]
    if not (paths := [x for x in paths if x.exists()]):
        raise FileNotFoundError(f"{sym}: no 2020-2024 M1 Parquet")
    if sym not in fm.FIXED_SPREAD:
        return sk.load_bid_ask(paths)
    m1 = load_m1(paths)
    assert m1["ts"].max() < datetime(2025, 1, 1, tzinfo=UTC), "2025+ must stay sealed"
    a = {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64), "volume": m1["volume"].to_numpy()}
    for x in "ohlc":
        a[f"bid_{x}"] = m1[f"bid_{x}"].to_numpy().astype(np.float64)
        a[f"ask_{x}"] = (m1[f"ask_{x}"].to_numpy().astype(np.float64) if not m1[f"ask_{x}"].null_count()
                         else a[f"bid_{x}"] + fm.FIXED_SPREAD[sym])
    return a


@lru_cache(maxsize=64)
def paths_of(key, cost_mult=1.0, trades_dir=str(TRADES), data_dir=None) -> tuple:
    """Per trade of one file: price-unit (per unit of leg A for pairs) 1-unit marks, cached. Each item:
    (t_in, t_out, side, ts, close, worst, R (1R), risk multiple of 1R (catastrophe stop), legs, usd_per_unit,
    pair) with legs = ((asset, side, close, worst), ...)."""
    d = Path(trades_dir)
    df = pd.read_csv(d / f"{key}.csv")
    meta = json.loads((d / f"{key}.json").read_text())
    assert not len(df) or df["t_out"].max() < SEAL, "2025+ must stay sealed"
    out = []
    if meta.get("kind") == "pair":
        A, B = meta["legs"]
        import pairs_trading_screen as ps                                     # noqa: PLC0415
        a, b = ps.align(_load(A, data_dir), _load(B, data_dir))
        for row in df.itertuples(index=False):
            p = np.searchsorted(a["ts"], row.t_in)
            q = max(np.searchsorted(a["ts"], row.t_out), p + 1)
            if p >= len(a["ts"]) or a["ts"][p] - row.t_in > 900:
                continue
            R, d_, sb, nb = row.R, row.side, row.side_b, row.notional_b
            mk = lambda x, s, e, f: s * ((x[f"bid_{f}"] if s > 0 else x[f"ask_{f}"])[p:q] / e - 1)   # noqa: E731
            wk = lambda x, s, e: s * ((x["bid_l"] if s > 0 else x["ask_h"])[p:q] / e - 1)            # noqa: E731
            ca, cb = mk(a, d_, row.entry, "c"), nb * mk(b, sb, row.entry_b, "c")
            wa, wb = wk(a, d_, row.entry), nb * wk(b, sb, row.entry_b)
            final = (row.r - (cost_mult - 1) * row.cost_r) * R
            close, worst = ca + cb, wa + wb
            extra = final - close[-1]
            close = close.copy()
            close[-1] = final
            legs = ((ASSETS.get(A, A[:3]), int(d_), ca, wa), (ASSETS.get(B, B[:3]), int(sb), cb, wb))
            out.append((int(row.t_in), int(row.t_out), int(d_), a["ts"][p:q], close,
                        np.minimum(worst + min(0.0, extra), close), R, 1.0, legs, 1.0, True))
        return tuple(out)
    sym = meta["symbol"]
    a = _load(sym, data_dir)
    asset = ASSETS.get(sym, sym[:5])
    for t_in, t_out, side, e, x, r, R, stop, cr in df[["t_in", "t_out", "side", "entry", "exit", "r", "R", "stop",
                                                       "cost_r"]].itertuples(index=False):
        p = np.searchsorted(a["ts"], t_in)
        q = max(np.searchsorted(a["ts"], t_out), p + 1)
        if p >= len(a["ts"]) or a["ts"][p] - t_in > 900:              # no M1 bars for it on disk
            continue
        r = r - (cost_mult - 1) * cr
        extra = r * R - (x - e) * side
        close = ((a["bid_c"] if side > 0 else a["ask_c"])[p:q] - e) * side + extra
        worst = ((a["bid_l"] if side > 0 else a["ask_h"])[p:q] - e) * side + extra
        final, mult = r * R, 1.0
        if not np.isfinite(stop):                                     # no stop: catastrophe stop at CAT_R x R
            mult = CAT_R
            if (hit := np.flatnonzero(worst <= -CAT_R * R)).size:
                k = hit[0]
                close, worst, final, t_out = close[:k + 1], worst[:k + 1], -CAT_R * R, a["ts"][p + k] + 60
        close = close.copy()
        close[-1] = final
        worst = np.minimum(worst, close)
        upu = 1.0 / e if sym.startswith("USD") else 1.0               # quote currency -> USD
        out.append((int(t_in), int(t_out), int(side), a["ts"][p:p + len(close)], close, worst, R, mult,
                    ((asset, int(side), close, worst),), upu, False))
    return tuple(out)


def book(risk: dict, rules, trades_dir=TRADES, start=None, end=None, data_dir=None) -> pd.DataFrame:
    """One row per trade of the chosen files, in $ per 1 lot (pairs: per $1 of leg A), with its risk %."""
    rows = []
    for key, rp in risk.items():
        meta = json.loads((Path(trades_dir) / f"{key}.json").read_text())
        sym = meta["symbol"]
        spec = rules["symbols"].get(sym) if meta.get("kind") != "pair" else None
        c = spec["contract_size"] if spec else 1.0
        for t_in, t_out, side, ts, close, worst, R1, mult, legs, upu, pair in paths_of(
                key, float(rules["cost_stress_mult"]), str(trades_dir), str(data_dir) if data_dir else None):
            if (start and t_in < start) or (end and t_in >= end):
                continue
            k = c * upu
            rows.append({"name": key, "sym": sym, "pair": pair, "side": side, "t_in": t_in, "t_out": int(ts[-1]) + 60
                         if len(ts) else t_out, "ts": ts, "close": close * k, "worst": worst * k, "risk_1lot": mult * R1 * k, "R1": R1 * k,
                         "legs": tuple((as_, s, cc * k, ww * k) for as_, s, cc, ww in legs), "risk_pct": rp,
                         "spec": spec})
    if not rows:
        raise ValueError("no trades in the selection")
    tr = pd.DataFrame(rows).sort_values("t_in").reset_index(drop=True)
    return tr


# ---- engine --------------------------------------------------------------------------------------------------
def lots_of(t, bal, rules) -> float:
    rp = t.risk_pct * (rules["dec_jan_risk_scale"] if datetime.fromtimestamp(t.t_in, UTC).month in (12, 1) else 1.0)
    target = rp / 100 * bal
    if t.pair:                                                        # ponytail: continuous legs, no lot rounding
        return target / t.risk_1lot if t.risk_1lot > 0 else 0.0
    s = t.spec
    return cp.lots_for(target, t.risk_1lot, s["min_lot"], s["lot_step"], rules["max_lot"],
                       rules["per_asset_safety_cap_usd"])[0]


def block_sim(trades, lots, rules, daily_ref=None, asset_ref=None):
    """One block of days at fixed lots: closes [(t, pnl, r)], grid, day id per grid point, equity paths vs the
    block start (e worst marks, ec close marks, b realized), first per-asset cap / daily-loss bars, cap days.
    daily_ref / asset_ref: the balance the % limits are taken from (default the starting balance)."""
    R = rules
    S = R["starting_balance"]
    daily = R["daily_loss_pct"] / 100 * (daily_ref or S) or np.inf
    acap = R["max_risk_per_asset_pct"] / 100 * (asset_ref or S) or np.inf
    pcap = R["daily_profit_cap_usd"] or np.inf
    chain_s = R["reopen_cooldown_min"] * 60
    keep = [(t, lo) for t, lo in zip(trades, lots) if lo]
    keep = discipline(keep, R)
    if not keep:
        return None
    grid = np.unique(np.concatenate([t.ts for t, _ in keep]))
    n = len(grid)
    gday = (grid - R["_reset_s"]) // 86400
    comm = lambda t, lo: (t.spec or {}).get("commission_per_lot", 0.0) * lo                 # noqa: E731

    def dense(i, v):                                              # forward-fill across other assets' minutes
        out = np.full(i[-1] - i[0] + 1, np.nan)
        out[i - i[0]] = v
        return pd.Series(out).ffill().to_numpy().copy()

    legs = []
    for t, lo in keep:
        i = np.searchsorted(grid, t.ts)
        c, w = dense(i, t.close * lo), dense(i, t.worst * lo)
        c[-1] -= comm(t, lo)
        w = np.minimum(w, c)
        legs.append({"t": t, "lo": lo, "i0": i[0], "i1": i[-1], "c": c, "w": w,
                     "legs": [(a, s, dense(i, cc * lo), dense(i, ww * lo)) for a, s, cc, ww in t.legs]})
    fired = []
    while np.isfinite(pcap):                                      # cap on the day's closed + floating at bar closes
        tot = np.zeros(n)
        for g in legs:
            tot[g["i0"]:g["i1"] + 1] += g["c"]
            tot[g["i1"] + 1:] += g["c"][-1]
        base = _day_base(tot, gday, legs)
        hit = np.flatnonzero((tot - base >= pcap) & ~np.isin(gday, fired))
        if not hit.size:
            break
        k = hit[0]
        fired.append(gday[k])
        end_k = np.flatnonzero(gday == gday[k])[-1]
        legs = [g for g in legs if not (k < g["i0"] <= end_k)]            # no new entries until the reset
        for g in legs:
            if g["i0"] <= k < g["i1"]:                                    # open at the cap: closed at that close
                m = k - g["i0"] + 1
                g["c"], g["w"], g["i1"] = g["c"][:m], g["w"][:m].copy(), k
                g["w"][-1] = g["c"][-1]
                g["legs"] = [(a, s, cc[:m], ww[:m]) for a, s, cc, ww in g["legs"]]
    e, ec, b = np.zeros(n), np.zeros(n), np.zeros(n)
    loss, last_close = {}, {}
    for g in sorted(legs, key=lambda g: g["t"].t_in):
        fin = g["c"][-1]
        e[g["i0"]:g["i1"] + 1] += g["w"]
        e[g["i1"] + 1:] += fin
        ec[g["i0"]:g["i1"] + 1] += g["c"]
        ec[g["i1"] + 1:] += fin
        b[g["i1"]:] += fin
        t_close = grid[g["i1"]] + 60
        for a, s, cc, ww in g["legs"]:
            key = (a, s)
            prev = last_close.get(key)
            chain = prev[1] if chain_s and prev and 0 <= g["t"].t_in - prev[0] <= chain_s else 0.0
            la = loss.setdefault(a, np.zeros(n))
            la[g["i0"]:g["i1"] + 1] += np.maximum(0.0, -ww) + chain
            if not prev or t_close >= prev[0]:
                last_close[key] = (t_close, chain + max(0.0, -cc[-1]))
    base = _day_base(b, gday, None)                                     # realized balance at each day's start
    first = lambda m: int(np.argmax(m)) if m.any() else None             # noqa: E731
    ends = np.r_[np.flatnonzero(gday[1:] != gday[:-1]), n - 1]
    return {"closes": sorted((grid[g["i1"]] + 60, g["c"][-1], g["c"][-1] / g["lo"] / g["t"].R1) for g in legs),
            "fired": len(fired), "grid": grid, "gday": gday, "e": e, "ec": ec, "b": b, "base": base,
            "day_end_b": b[ends], "day_end_base": base[ends], "days": gday[ends],
            "emin": float((e - base).min()), "asset_max": {a: v.max() for a, v in loss.items()},
            "asset_hit": {a: first(v >= acap) for a, v in loss.items()}, "daily_hit": first(e - base <= -daily)}


def _day_base(path, gday, legs) -> np.ndarray:
    """Realized balance (vs block start) at the start of each grid point's day: closes before the day began."""
    if legs is not None:                                              # profit-cap pass: realized from the legs
        n = len(gday)
        b = np.zeros(n)
        for g in legs:
            b[g["i1"]:] += g["c"][-1]
        path = b
    starts = np.r_[0, np.flatnonzero(gday[1:] != gday[:-1]) + 1]
    sb = np.r_[0.0, path[starts[1:] - 1]]
    return np.repeat(sb, np.diff(np.r_[starts, len(gday)]))


def discipline(keep, R):
    """max_losses_per_day / stop_after_first_win: skip entries after the day's N-th losing / first winning close."""
    if not R["max_losses_per_day"] and not R["stop_after_first_win"]:
        return keep
    out = []
    for t, lo in sorted(keep, key=lambda x: x[0].t_in):
        day = (t.t_in - R["_reset_s"]) // 86400
        done = [(u.close[-1]) for u, _ in out if u.t_out <= t.t_in and (u.t_out - 60 - R["_reset_s"]) // 86400 == day]
        if R["max_losses_per_day"] and sum(x < 0 for x in done) >= R["max_losses_per_day"]:
            continue
        if R["stop_after_first_win"] and any(x > 0 for x in done):
            continue
        out.append((t, lo))
    return out


def blocks(tr, reset_s) -> list[tuple]:
    """Groups of trades whose days are linked by a position held over a reset."""
    d0 = ((tr["t_in"].to_numpy() - reset_s) // 86400)
    d1 = ((tr["t_out"].to_numpy() - 60 - reset_s) // 86400)
    out, cur, hi = [], [], None
    for i in np.argsort(d0, kind="stable"):
        if cur and d0[i] > hi:
            out.append(cur)
            cur = []
        cur.append(i)
        hi = max(hi, d1[i]) if len(cur) > 1 else d1[i]
    if cur:
        out.append(cur)
    rows = list(tr.itertuples())
    return [(int(d0[g[0]]), [rows[i] for i in g]) for g in out]


def evaluate(tr, rules, start_ts=None, end_ts=None) -> dict:
    """Rolling Monday starts + one never-stopped account. Returns starts' outcomes and the full run."""
    R = rules
    S = R["starting_balance"]
    dd = R["max_dd_pct"] / 100 * S or np.inf
    targets = [R["phase1_target_pct"], R["phase2_target_pct"]][:R["eval_phases"]]
    pay_t = (R["payout_buffer_pct"] + R["payout_min_profit_pct"]) / 100 * S
    blks = blocks(tr, R["_reset_s"])
    first_t = np.array([ts[0].t_in for _, ts in blks])
    memo = {}

    def play(bal, i, ts, scaled=False):
        lots = tuple(float(lots_of(t, bal, R)) for t in ts)
        d_ref = bal if scaled or R["daily_loss_base"] == "day_start" else S
        a_ref = bal if scaled else S
        key = (i, lots, round(d_ref, 6), round(a_ref, 6))
        if key not in memo:
            memo[key] = block_sim(ts, lots, R, d_ref, a_ref)
        return memo[key]

    def floor_path(o, ds, hwm, scaled=False):
        dd_ = dd * ds / S if scaled else dd                                # never-stopped run: % of the balance
        lock = (lambda x: np.minimum(x, S)) if R["trailing_lock_at_start"] else (lambda x: x)   # noqa: E731
        m = R["dd_mode"]
        if m == "static":
            return np.full(len(o["e"]), S - dd)
        if m == "trailing_eod_closed":
            return np.full(len(o["e"]), lock(hwm - dd_))
        src = o["b"] if m == "trailing_closed_intraday" else o["ec"]
        return lock(np.maximum(hwm, ds + np.maximum.accumulate(src)) - dd_)

    def account(i0, stop):
        bal, hwm, best, phase, tdays, n, net_r, worst_day, amax = S, S, 0.0, 0, 0, 0, 0.0, 0.0, {}
        hits, dhits, ddhits, capped, t_phase, t_pay, t_target, curve = 0, 0, 0, 0, [], None, None, []
        for bi, (d, ts) in enumerate(blks[i0:], start=i0):
            o = play(bal, bi, ts, scaled=not stop)
            if o is None:
                continue
            ds = bal
            for a, v in o["asset_max"].items():
                amax[a] = max(amax.get(a, 0.0), v)
            worst_day = min(worst_day, o["emin"])
            hits += any(i is not None for i in o["asset_hit"].values())
            dhits += o["daily_hit"] is not None
            capped += o["fired"]
            fl = floor_path(o, ds, hwm, scaled=not stop)
            dd_hit = np.flatnonzero(ds + o["e"] < fl - 1e-9) if np.isfinite(dd) else np.array([], int)
            ddhits += bool(dd_hit.size)
            if stop:
                ev = [(i, f"asset {a}") for a, i in o["asset_hit"].items() if i is not None]
                if o["daily_hit"] is not None:
                    ev.append((o["daily_hit"], "daily"))
                if dd_hit.size:
                    ev.append((int(dd_hit[0]), "trailing" if R["dd_mode"] != "static" else "max_dd"))
                if ev:
                    i, why = min(ev)
                    return {"end": why, "t": o["grid"][i], "phase": phase, "t_phase": t_phase, "t100": t_target,
                            "amax": amax, "worst_day": worst_day}
            for _, pnl, r in o["closes"]:
                n, net_r = n + 1, net_r + r
            day_pnl = o["day_end_b"] - o["day_end_base"]
            tdays += len(day_pnl)
            best = max(best, day_pnl.max())
            bal = ds + o["b"][-1]
            if R["dd_mode"] == "trailing_eod_closed":
                hwm = max(hwm, ds + o["day_end_b"].max())
            elif R["dd_mode"] == "trailing_hwm_intraday":
                hwm = max(hwm, ds + o["ec"].max())
            else:
                hwm = max(hwm, ds + o["b"].max())
            t_last = o["closes"][-1][0]
            curve.append((t_last, bal))
            prof = bal - S
            if phase < len(targets):
                if prof >= targets[phase] / 100 * S and tdays >= R["min_trading_days"]:
                    t_phase.append(t_last)
                    phase += 1
                    if stop:
                        bal, hwm, best, tdays = S, S, 0.0, 0
                continue
            if prof >= pay_t and t_target is None:
                t_target = t_last
            cons = R["consistency_best_day_pct"]
            if stop and prof >= pay_t and prof > 0 and (not cons or best <= cons / 100 * prof) and \
                    tdays >= R["min_trading_days"]:
                return {"end": "payout", "t": t_last, "phase": phase, "t_phase": t_phase, "t100": t_target,
                        "best": best, "payout": prof, "amax": amax, "worst_day": worst_day}
        return {"end": "open", "t": None, "phase": phase, "t_phase": t_phase, "t100": t_target, "bal": bal, "n": n,
                "net_r": net_r, "amax": amax, "worst_day": worst_day, "hits": hits, "daily_days": dhits,
                "dd_days": ddhits, "capped": capped, "curve": curve}

    full = account(0, stop=False)
    t0 = tr["t_in"].min() if start_ts is None else start_ts
    t1 = tr["t_in"].max() if end_ts is None else end_ts
    lo = pd.Timestamp(t0, unit="s", tz="UTC") + pd.Timedelta(days=28)
    hi = pd.Timestamp(t1, unit="s", tz="UTC") - pd.Timedelta(days=366)
    if hi <= lo:
        hi = pd.Timestamp(t1, unit="s", tz="UTC") - pd.Timedelta(days=30)
    starts = pd.date_range(lo.normalize(), hi, freq="W-MON", tz="UTC")
    res = []
    for s in starts:
        o = account(int(np.searchsorted(first_t, int(s.timestamp()))), stop=True)
        st = s.timestamp()
        o["days"] = (o["t"] - st) / 86400 if o["t"] else np.nan
        o["d100"] = (o["t100"] - st) / 86400 if o["t100"] else np.nan
        o["d_pass"] = [(x - st) / 86400 for x in o["t_phase"]]
        res.append(o)
    return {"starts": res, "full": full, "n_starts": len(starts), "first_start": str(starts[0].date()) if len(starts) else None,
            "last_start": str(starts[-1].date()) if len(starts) else None}


def summarize(ev, rules, years=None) -> dict:
    """Generic summary of evaluate(): rates in % of starts."""
    R, res, full = rules, ev["starts"], ev["full"]
    S = R["starting_balance"]
    ends = pd.Series([o["end"] for o in res], dtype=object)
    pct = lambda m: float(m.mean() * 100) if len(ends) else np.nan              # noqa: E731
    pay = [o for o in res if o["end"] == "payout"]
    span = years or max((full["curve"][-1][0] - full["curve"][0][0]) / (365.25 * 86400), 1e-9) if full["curve"] else 1
    assets = sorted(set().union(*[o["amax"] for o in res], full["amax"]))
    out = {"starts": len(res), "first_start": ev["first_start"], "last_start": ev["last_start"],
           **{f"phase{k + 1}_pass_%": pct(pd.Series([len(o["t_phase"]) > k for o in res])) for k in range(R["eval_phases"])},
           "payout_%": pct(ends == "payout"), "breach_daily_%": pct(ends == "daily"),
           "breach_dd_%": pct(ends.isin(["trailing", "max_dd"])), "breach_asset_%": pct(ends.str.startswith("asset")),
           "open_%": pct(ends == "open"),
           "breach_by_asset": ends[ends.str.startswith("asset")].str.split().str[1].value_counts().to_dict(),
           "days_to_pass_med": float(np.median([o["d_pass"][0] for o in res if o["d_pass"]])) if any(o["d_pass"] for o in res) else None,
           "days_to_payout_med": float(np.median([o["days"] for o in pay])) if pay else None,
           "days_to_target_med": float(np.nanmedian([o["d100"] for o in res])) if any(np.isfinite(o["d100"]) for o in res) else None,
           "payout_$_med": float(np.median([o["payout"] for o in pay])) if pay else None,
           "best_day_$_med": float(np.median([o["best"] for o in pay])) if pay else None,
           "expected_payout_$": float(np.mean([o["payout"] if o["end"] == "payout" else 0.0 for o in res]) * R["profit_split_pct"] / 100) if res else None,
           "full_return_$": full["bal"] - S, "full_return_%": (full["bal"] / S - 1) * 100,
           "full_trades": full["n"], "trades_per_yr": full["n"] / span, "full_net_R": full["net_r"],
           "full_asset_cap_days": full["hits"], "full_daily_breach_days": full["daily_days"],
           "full_dd_breach_days": full["dd_days"], "full_capped_days": full["capped"],
           "max_day_loss_$": -min([o["worst_day"] for o in res] + [full["worst_day"]]),
           **{f"open_loss_{a}_$": max([o["amax"].get(a, 0.0) for o in res] + [full["amax"].get(a, 0.0)]) for a in assets},
           "limits": {"daily_loss_$": R["daily_loss_pct"] / 100 * S, "max_dd_$": R["max_dd_pct"] / 100 * S,
                      "asset_cap_$": R["max_risk_per_asset_pct"] / 100 * S,
                      "payout_target_$": (R["payout_buffer_pct"] + R["payout_min_profit_pct"]) / 100 * S,
                      "phase_targets_%": [R["phase1_target_pct"], R["phase2_target_pct"]][:R["eval_phases"]]}}
    curve = full["curve"]
    out["curve"] = [{"time": int(t), "value": round(float(v), 2)} for t, v in curve]
    return out


WINDOW = (int(datetime(2020, 1, 1, tzinfo=UTC).timestamp()), int(datetime(2024, 12, 31, tzinfo=UTC).timestamp()))


def run(risk: dict, rules: dict, start=None, end=None, trades_dir=TRADES, data_dir=None) -> dict:
    """risk {key: % per trade or None (rules risk_pct)}. start / end: epoch seconds (default 2020-01-01 /
    2024-12-31, trades with t_in in [start, end + 1 day)); 2025+ refused."""
    start, end = start or WINDOW[0], end or WINDOW[1]
    if start >= SEAL or end >= SEAL:
        raise ValueError("2025-2026 is the sealed holdout: refused")
    risk = {k: (v if v else rules["risk_pct"]) for k, v in risk.items()}
    tr = book(risk, rules, trades_dir, start, end + 86400, data_dir)
    ev = evaluate(tr, rules, start, end)
    return {"rules": {k: v for k, v in rules.items() if not k.startswith("_")}, "risk": risk, **summarize(ev, rules)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default=None, choices=list(PRESETS))
    ap.add_argument("--keys", required=True, help="comma list of trade-file keys (research/out/trades)")
    ap.add_argument("--risk", type=float, default=None, help="risk %% per trade (default: rules risk_pct)")
    ap.add_argument("--set", action="append", default=[], metavar="RULE=VALUE")
    args = ap.parse_args()
    over = {}
    for it in args.set:
        k, v = it.split("=", 1)
        d = RULES.get(k)
        over[k] = (v.lower() in ("1", "true", "yes")) if isinstance(d, bool) else type(d)(v) if isinstance(d, (int, float)) else v
    if args.risk:
        over["risk_pct"] = args.risk
    rules = rules_of(over, args.preset)
    out = run({k: None for k in args.keys.split(",")}, rules)
    out.pop("curve")
    print(json.dumps({k: v for k, v in out.items() if k != "rules"}, indent=1, default=float))


if __name__ == "__main__":
    main()
