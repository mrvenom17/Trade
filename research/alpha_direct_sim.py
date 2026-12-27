"""Alpha Capital Direct $2,500 feasibility: MT5 lot rounding + the account's rules on our books, 2020-2024. Read-only.

    PYTHONPATH=python:research python research/alpha_direct_sim.py [--us100-contract 1] [--books "EUR+NA,EUR+#2"]

Trades: the screens' exported per-trade files (research/out/trades, net R at their modelled costs):
  lead   (B)  #1 xau_ny_mom + #4 eurusd_fade_short + NAS100 Noise-Area band+VWAP L/S (1.5R catastrophe stop)
  backup      #1 + #4 + #2 nas100_open_mom
  gold-free   EUR+NA (#4 + Noise-Area), EUR+#2 (#4 + #2): no XAU min-lot overshoot
Sizing: target $ = risk% x current balance; lots = floor(target / ($ risk of 1 lot) / 0.01) x 0.01, at most
1.25 lots. If that is < 0.01, the trade takes 0.01 lot when 0.01 lot risks <= $22 (min-lot overshoot), else it is
skipped. $ risk of 1 lot = 1R (stop distance; Noise-Area: 1.5R catastrophe stop) x contract size.
P&L = net R x 1R x contract x lots. Open loss = max adverse excursion (M1 bid low for longs, ask high for shorts,
entry bar included) x contract x lots.
Rules (Alpha Direct $2,500): daily loss $75 (3% of start) from the day's start balance, day = 22:01 UTC to
22:01 UTC; trailing drawdown $125 (5%) under the balance high-water mark, floor locked at $2,500 once reached;
per-asset open loss <= $25; first payout at +$100 (4%) with best day <= 15% of total profit.
Daily-loss and trailing checks are run two ways:
  realized      closed P&L only, booked on the exit's day
  conservative  every trade of the day at its worst open loss at the same time (gains of the day ignored)
Rolling starts: a fresh $2,500 account on each Monday 2020-2023 runs until payout-eligible, a breach, or the data
end. 2025+ is refused. ponytail: the trade list is the screens' own (no re-sizing feedback into signals).
"""
import argparse
from datetime import UTC, datetime

import numpy as np
import pandas as pd

import five_market_atr_screen as fm
from msle import copilot as cp
from walk_forward import OUT

START, DAILY, TRAIL, ASSET_CAP, SAFETY_CAP = 2500.0, 75.0, 125.0, 25.0, 22.0
TARGET, BEST_DAY, STEP, MIN_LOT, MAX_LOT = 100.0, 0.15, 0.01, 0.01, 1.25
RESET_S = 22 * 3600 + 60                                         # 22:01 UTC
SEAL = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp())
STREAMS = {"#1 XAU": ("five_market__xauusd__1_xau_ny_mom", "XAUUSD", None),
           "#4 EUR": ("five_market__eurusd__4_eurusd_fade_short", "EURUSD", None),
           "NA US100": ("nas100_noise_area__band_vwap_l_s", "USATECHIDXUSD", 1.5),
           "#2 US100": ("five_market__usatechidxusd__2_nas100_open_mom", "USATECHIDXUSD", None),
           "#6 XAU": ("five_market__xauusd__6_xau_ny_typ_mom", "XAUUSD", None),
           "NA-band US100": ("nas100_noise_area__band_l_s", "USATECHIDXUSD", 1.5),
           "IVB-A US100": ("nas100_ib_ivb__ivb_a_long_buy_stop_stop_opp_2r", "USATECHIDXUSD", None)}
BOOKS = {"lead B": ("#1 XAU", "#4 EUR", "NA US100"), "backup": ("#1 XAU", "#4 EUR", "#2 US100"),
         "EUR+NA": ("#4 EUR", "NA US100"), "EUR+#2": ("#4 EUR", "#2 US100"),
         "ALL7": ("#1 XAU", "#6 XAU", "#4 EUR", "#2 US100", "NA-band US100", "NA US100", "IVB-A US100"),
         "NO_GOLD_5": ("#4 EUR", "#2 US100", "NA-band US100", "NA US100", "IVB-A US100"),
         "NO_GOLD_3_NA": ("#4 EUR", "NA US100", "IVB-A US100"),
         "NO_GOLD_3_OPEN": ("#4 EUR", "#2 US100", "IVB-A US100")}
ASSETS = {"XAUUSD": "XAU", "EURUSD": "EUR", "USATECHIDXUSD": "US100"}
CHAIN_S = 600                                                     # 10-minute same asset + side chain


def alpha_day(t):
    return (np.asarray(t, dtype=np.int64) - RESET_S) // 86400


def lots_for(target, risk_1lot):
    """MT5 lots for a $ target (msle.copilot.lots_for, the co-pilot's own rule); 0 = skipped.
    Returns (lots, min-lot overshoot?)."""
    out = [cp.lots_for(target, x, MIN_LOT, STEP, MAX_LOT, SAFETY_CAP) for x in np.atleast_1d(risk_1lot)]
    lots = np.array([o[0] for o in out])
    return lots, np.array(["overshoot" in o[1] for o in out])


def load_trades(contract) -> dict:
    out, data = {}, {}
    for name, (key, sym, cat) in STREAMS.items():
        df = pd.read_csv(OUT / "trades" / f"{key}.csv")
        assert df["t_out"].max() < SEAL, "2025+ must stay sealed"
        a = data.setdefault(sym, fm.load(sym))
        i0, i1 = np.searchsorted(a["ts"], df["t_in"]), np.searchsorted(a["ts"], df["t_out"])
        mae = np.array([max(0.0, e - a["bid_l"][p:q].min()) if s > 0 else max(0.0, a["ask_h"][p:q].max() - e)
                        for e, s, p, q in zip(df["entry"], df["side"], i0, np.maximum(i1, i0 + 1))])
        r, R = df["r"].to_numpy(), df["R"].to_numpy()
        if cat:                                                       # catastrophe stop: loss capped at cat x R
            hit = mae > cat * R
            r, mae = np.where(hit, -cat, r), np.minimum(mae, cat * R)
        stop_px = R * (cat or 1.0)
        out[name] = pd.DataFrame({"t_in": df["t_in"], "t_out": df["t_out"], "side": df["side"], "r": r,
                                  "risk_1lot": stop_px * contract[sym], "mae_1lot": mae * contract[sym],
                                  "pnl_1lot": r * R * contract[sym], "asset": name})
    return out


def run(tr: pd.DataFrame, risk_pct: float, conservative: bool) -> dict:
    """One account from tr's first trade: stops at payout eligibility or a breach."""
    bal, hwm, day, day_start, day_worst, best, n = START, START, None, START, 0.0, 0.0, 0
    daily, t100, worst_day, open_max = {}, None, 0.0, {}
    out = lambda **k: {**k, "worst_day": worst_day, "open_max": open_max}          # noqa: E731
    for t_out, r1, m1, p1, a in zip(tr["t_out"].to_numpy(), tr["risk_1lot"].to_numpy(), tr["mae_1lot"].to_numpy(),
                                    tr["pnl_1lot"].to_numpy(), tr["asset"].to_numpy()):
        lots, _ = lots_for(risk_pct / 100 * bal, np.array([r1]))
        lots = float(lots[0])
        if not lots:
            continue
        d = alpha_day(t_out)
        if d != day:
            day, day_start, day_worst = d, bal, 0.0
        pnl = p1 * lots
        open_max[a] = max(open_max.get(a, 0.0), m1 * lots)
        floor_trail = min(hwm - TRAIL, START)                        # trails the HWM, locked at $2,500
        if conservative:                                              # all of the day's trades at their worst at once
            day_worst += min(-m1 * lots, pnl)
            worst_day = min(worst_day, day_worst)
            if day_worst <= -DAILY:
                return out(end="daily", t=t_out, trades=n, t100=t100)
            if day_start + day_worst < floor_trail:
                return out(end="trailing", t=t_out, trades=n, t100=t100)
        bal += pnl
        n += 1
        daily[d] = daily.get(d, 0.0) + pnl
        if not conservative:
            worst_day = min(worst_day, bal - day_start)
            if bal - day_start <= -DAILY:
                return out(end="daily", t=t_out, trades=n, t100=t100)
            if bal < floor_trail:
                return out(end="trailing", t=t_out, trades=n, t100=t100)
        hwm = max(hwm, bal)
        best = max(best, daily[d])
        prof = bal - START
        if prof >= TARGET and t100 is None:
            t100 = t_out
        if prof >= TARGET and best <= BEST_DAY * prof:
            return out(end="payout", t=t_out, trades=n, best_share=best / prof, best=best, t100=t100)
    return out(end="open", t=None, trades=n, t100=t100)


def feasibility(trs, risk_pct) -> list[dict]:
    rows = []
    for name, tr in trs.items():
        lots, over = lots_for(risk_pct / 100 * START, tr["risk_1lot"].to_numpy())
        taken = lots > 0
        risk_usd = lots * tr["risk_1lot"].to_numpy()
        open_loss = lots * tr["mae_1lot"].to_numpy()
        rows.append({"risk_pct": risk_pct, "asset": name, "trades": len(tr), "skipped_0.01>$22": int((~taken).sum()),
                     "min_lot_overshoot": int(over.sum()), "lots_med": np.median(lots[taken]) if taken.any() else np.nan,
                     "risk_$_med": np.median(risk_usd[taken]), "risk_$_max": risk_usd[taken].max(),
                     "actual_risk_pct_med": np.median(risk_usd[taken]) / START * 100,
                     "worst_open_loss_$": open_loss.max(), "open_loss>$25": int((open_loss > ASSET_CAP).sum()),
                     "net_$_per_trade": (lots * tr["pnl_1lot"].to_numpy())[taken].mean()})
    return rows


def paths(contract, names) -> pd.DataFrame:
    """Each trade's 1-lot P&L marked at every M1 bar close while open (longs at bid, shorts at ask), plus the
    export's extra per-trade cost beyond the fill prices; the last mark is replaced by the export's net P&L."""
    rows, data = [], {}
    for name in names:
        key, sym, cat = STREAMS[name]
        assert not cat, "profit-cap diagnostic: catastrophe-stop streams not modelled"
        df = pd.read_csv(OUT / "trades" / f"{key}.csv")
        assert df["t_out"].max() < SEAL, "2025+ must stay sealed"
        a, c = data.setdefault(sym, fm.load(sym)), contract[sym]
        for t_in, t_out, side, e, x, r, R in df[["t_in", "t_out", "side", "entry", "exit", "r", "R"]].itertuples(False):
            p, q = np.searchsorted(a["ts"], t_in), max(np.searchsorted(a["ts"], t_out), np.searchsorted(a["ts"], t_in) + 1)
            extra = r * R - (x - e) * side                            # costs beyond the fills (EUR commission model)
            mark = (a["bid_c"][p:q] if side > 0 else a["ask_c"][p:q]) - e
            rows.append({"asset": name, "t_in": t_in, "t_out": t_out, "R1": R * c, "risk_1lot": R * c,
                         "ts": a["ts"][p:q] + 60, "pnl": np.append((mark[:-1] * side + extra) * c, r * R * c)})
    tr = pd.DataFrame(rows).sort_values("t_in").reset_index(drop=True)
    tr["day"] = alpha_day(tr["t_in"])
    assert (tr["day"] == alpha_day(tr["t_out"])).all(), "a trade spans a 22:01 UTC reset"
    return tr


def day_outcome(day_tr, lots, cap):
    """One Alpha day with fixed lots per trade: [(t_close, pnl, r)], and whether the cap fired.
    Cap: once closed + floating P&L (marked at bar closes) >= cap, close everything at that close; no new entries."""
    grid = np.unique(np.concatenate([t.ts for t in day_tr]))
    contrib = []
    for t, lo in zip(day_tr, lots):
        v = np.zeros(len(grid))
        i = np.searchsorted(grid, t.ts)
        v[i] = t.pnl * lo
        v[i[-1]:] = t.pnl[-1] * lo                                    # closed: final P&L from then on
        contrib.append(v)
    total = np.sum(contrib, axis=0)
    hit = np.flatnonzero(total >= cap)
    k = hit[0] if len(hit) else None
    out = []
    for t, lo, v in zip(day_tr, lots, contrib):
        if not lo:
            continue
        if k is None or t.t_out <= grid[k]:
            out.append((t.t_out, v[-1], t.pnl[-1] / t.R1))
        elif t.ts[0] <= grid[k]:                                      # open at the cap: closed at that mark
            out.append((grid[k], v[k], v[k] / lo / t.R1))
    return sorted(out), k is not None


def cap_diag(tr, risk_pct, cap):
    """Rolling starts + one full 2020-2024 account, sized on the balance at each entry, realized checks."""
    days = [(d, list(g.itertuples())) for d, g in tr.groupby("day")]
    memo = {}

    def play(bal, d, ts):
        lots = tuple(float(lots_for(risk_pct / 100 * bal, np.array([t.risk_1lot]))[0][0]) for t in ts)
        if (d, lots) not in memo:
            memo[(d, lots)] = day_outcome(ts, lots, cap)
        return memo[(d, lots)]

    def account(i0, stop):
        bal, hwm, best, t100, n, net_r, capped = START, START, 0.0, None, 0, 0.0, 0
        for d, ts in days[i0:]:
            closes, fired = play(bal, d, ts)
            day_start, today = bal, 0.0
            capped += fired
            for t, pnl, r in closes:
                bal += pnl
                today += pnl
                n, net_r = n + 1, net_r + r
                if stop and (bal - day_start <= -DAILY or bal < min(hwm - TRAIL, START)):
                    return {"end": "daily" if bal - day_start <= -DAILY else "trailing", "t": t, "t100": t100}
            hwm, best = max(hwm, bal), max(best, today)
            prof = bal - START
            if closes and prof >= TARGET and t100 is None:
                t100 = closes[-1][0]
            if stop and closes and prof >= TARGET and best <= BEST_DAY * prof:
                return {"end": "payout", "t": closes[-1][0], "t100": t100, "best": best}
        return {"end": "open", "t": None, "t100": t100, "bal": bal, "n": n, "net_r": net_r, "capped": capped}

    full = account(0, stop=False)
    starts = pd.date_range("2020-02-03", "2023-12-25", freq="W-MON", tz="UTC")
    first = np.array([ts[0].t_in for _, ts in days])
    res = []
    for s in starts:
        o = account(int(np.searchsorted(first, int(s.timestamp()))), stop=True)
        o["days"] = (o["t"] - s.timestamp()) / 86400 if o["t"] else np.nan
        o["d100"] = (o["t100"] - s.timestamp()) / 86400 if o["t100"] else np.nan
        res.append(o)
    ends = pd.Series([o["end"] for o in res])
    pay = [o for o in res if o["end"] == "payout"]
    return {"risk_pct": risk_pct, "daily_cap_$": cap, "total_return_$": full["bal"] - START,
            "total_return_%": (full["bal"] / START - 1) * 100, "trades": full["n"], "net_R": full["net_r"],
            "capped_days": full["capped"], "payout_pct": (ends == "payout").mean() * 100,
            "trail_breach_pct": (ends == "trailing").mean() * 100, "daily_breach_pct": (ends == "daily").mean() * 100,
            "open_pct": (ends == "open").mean() * 100, "best_day_$_med": np.median([o["best"] for o in pay]) if pay else np.nan,
            "days_to_+$100_med": np.nanmedian([o["d100"] for o in res]),
            "days_to_payout_med": np.median([o["days"] for o in pay]) if pay else np.nan}


# ---- minute engine: per-asset $25 open loss as a hard breach (--matrix) ----------------------------------------
def minute_paths(contract, names) -> pd.DataFrame:
    """Per trade, 1-lot P&L at each M1 bar it is open: `close` (bar close; last = the export's net) and `worst`
    (bar low for longs at bid, bar high for shorts at ask), with the export's costs beyond the fills.
    Catastrophe-stop streams exit at -cat x R on the first bar whose worst reaches it."""
    rows, data = [], {}
    for name in names:
        key, sym, cat = STREAMS[name]
        df = pd.read_csv(OUT / "trades" / f"{key}.csv")
        assert df["t_out"].max() < SEAL, "2025+ must stay sealed"
        a, c = data.setdefault(sym, fm.load(sym)), contract[sym]
        for t_in, t_out, side, e, x, r, R in df[["t_in", "t_out", "side", "entry", "exit", "r", "R"]].itertuples(False):
            p = np.searchsorted(a["ts"], t_in)
            q = max(np.searchsorted(a["ts"], t_out), p + 1)
            extra = r * R - (x - e) * side
            close = ((a["bid_c"] if side > 0 else a["ask_c"])[p:q] - e) * side + extra
            worst = ((a["bid_l"] if side > 0 else a["ask_h"])[p:q] - e) * side + extra
            final = r * R
            if cat and (hit := np.flatnonzero(worst <= -cat * R)).size:
                k = hit[0]
                close, worst, final, r, t_out = close[:k + 1], worst[:k + 1], -cat * R, -cat, a["ts"][p + k] + 60
            close[-1] = final
            worst = np.minimum(worst, close)
            rows.append({"name": name, "asset": ASSETS[sym], "side": side, "t_in": t_in, "t_out": t_out,
                         "risk_1lot": (cat or 1.0) * R * c, "R1": R * c, "ts": a["ts"][p:p + len(close)],
                         "close": close * c, "worst": worst * c})
    tr = pd.DataFrame(rows).sort_values("t_in").reset_index(drop=True)
    tr["day"] = alpha_day(tr["t_in"])
    assert (tr["day"] == alpha_day(tr["t_out"])).all(), "a trade spans a 22:01 UTC reset"
    return tr


def day_sim(trades, lots, cap):
    """One Alpha day at fixed lots. Returns closes, cap fired, the minute grid, equity e (worst marks) and realized
    b paths vs the day's start, the first bar each asset's open loss reaches $25 and the first daily-loss bar.
    Asset open loss = losing open positions only (no netting with winners) + realized losses chained to an open
    position by the 10-minute same asset + side rule."""
    keep = [(t, lo) for t, lo in zip(trades, lots) if lo]
    if not keep:
        return None
    grid = np.unique(np.concatenate([t.ts for t, _ in keep]))
    n = len(grid)

    def dense(i, v):                                              # forward-fill across the other assets' minutes
        out = np.full(i[-1] - i[0] + 1, np.nan)
        out[i - i[0]] = v
        return pd.Series(out).ffill().to_numpy()

    legs = []
    for t, lo in keep:
        i = np.searchsorted(grid, t.ts)
        legs.append({"t": t, "lo": lo, "i0": i[0], "i1": i[-1], "c": dense(i, t.close * lo), "w": dense(i, t.worst * lo)})
    fired = False
    if np.isfinite(cap):                                          # cap on closed + floating at bar closes
        tot = np.zeros(n)
        for g in legs:
            tot[g["i0"]:g["i1"] + 1] += g["c"]
            tot[g["i1"] + 1:] += g["c"][-1]
        if (hit := np.flatnonzero(tot >= cap)).size:
            k, fired = hit[0], True
            legs = [g for g in legs if g["i0"] <= k]
            for g in legs:
                if g["i1"] > k:                                   # closed at that bar's close
                    g["c"], g["w"], g["i1"] = g["c"][:k - g["i0"] + 1], g["w"][:k - g["i0"] + 1].copy(), k
                    g["w"][-1] = g["c"][-1]
    e, b = np.zeros(n), np.zeros(n)
    loss = {}
    last_close = {}                                                   # (asset, side) -> (t_close, chained loss)
    for g in sorted(legs, key=lambda g: g["t"].t_in):
        t, fin = g["t"], g["c"][-1]
        e[g["i0"]:g["i1"] + 1] += g["w"]
        e[g["i1"] + 1:] += fin
        b[g["i1"]:] += fin
        key = (t.asset, t.side)
        prev = last_close.get(key)
        chain = prev[1] if prev and 0 <= t.t_in - prev[0] <= CHAIN_S else 0.0
        la = loss.setdefault(t.asset, np.zeros(n))
        la[g["i0"]:g["i1"] + 1] += np.maximum(0.0, -g["w"]) + chain
        t_close = grid[g["i1"]] + 60
        if not prev or t_close >= prev[0]:
            last_close[key] = (t_close, chain + max(0.0, -fin))
    first = lambda m: int(np.argmax(m)) if m.any() else None          # noqa: E731
    return {"closes": sorted((grid[g["i1"]] + 60, g["c"][-1], g["c"][-1] / g["lo"] / g["t"].R1) for g in legs),
            "fired": fired, "grid": grid, "e": e, "b": b, "emin": e.min(), "bmax": b.max(),
            "asset_max": {a: v.max() for a, v in loss.items()},
            "asset_hit": {a: first(v >= ASSET_CAP) for a, v in loss.items()}, "daily_hit": first(e <= -DAILY)}


def matrix_row(tr, risk_pct, cap, label):
    """204 rolling starts + one full 2020-2024 account (sized on the day's start balance; every check per minute)."""
    days = [(d, list(g.itertuples())) for d, g in tr.groupby("day")]
    first_t = np.array([ts[0].t_in for _, ts in days])
    memo = {}

    def play(bal, d, ts):
        lots = tuple(float(lots_for(risk_pct / 100 * bal, np.array([t.risk_1lot]))[0][0]) for t in ts)
        if (d, lots) not in memo:
            memo[(d, lots)] = day_sim(ts, lots, cap)
        return memo[(d, lots)]

    def account(i0, stop):
        bal, hwm, best, t100, n, net_r, worst_day, amax = START, START, 0.0, None, 0, 0.0, 0.0, {}
        hits = 0                                                      # full run: days with a $25 per-asset hit
        for d, ts in days[i0:]:
            o = play(bal, d, ts)
            if o is None:
                continue
            ds = bal
            for a, v in o["asset_max"].items():
                amax[a] = max(amax.get(a, 0.0), v)
            worst_day = min(worst_day, o["emin"])
            hits += any(i is not None for i in o["asset_hit"].values())
            if stop:
                ev = [(i, f"asset {a}") for a, i in o["asset_hit"].items() if i is not None]
                if o["daily_hit"] is not None:
                    ev.append((o["daily_hit"], "daily"))
                if ds + o["emin"] < min(max(hwm, ds + o["bmax"]) - TRAIL, START):
                    fl = np.minimum(np.maximum(hwm, ds + np.maximum.accumulate(o["b"])) - TRAIL, START)
                    if (m := ds + o["e"] < fl).any():
                        ev.append((int(np.argmax(m)), "trailing"))
                if ev:
                    i, why = min(ev)
                    return {"end": why, "t": o["grid"][i], "t100": t100, "amax": amax, "worst_day": worst_day}
            for _, pnl, r in o["closes"]:
                n, net_r = n + 1, net_r + r
            bal = ds + o["b"][-1]
            hwm, best = max(hwm, ds + o["bmax"]), max(best, o["b"][-1])
            prof, t_last = bal - START, o["closes"][-1][0]
            if prof >= TARGET and t100 is None:
                t100 = t_last
            if stop and prof >= TARGET and best <= BEST_DAY * prof:
                return {"end": "payout", "t": t_last, "t100": t100, "best": best, "amax": amax, "worst_day": worst_day}
        return {"end": "open", "t": None, "t100": t100, "bal": bal, "n": n, "net_r": net_r, "amax": amax,
                "worst_day": worst_day, "hits": hits}

    full = account(0, stop=False)
    res = []
    for s in pd.date_range("2020-02-03", "2023-12-25", freq="W-MON", tz="UTC"):
        o = account(int(np.searchsorted(first_t, int(s.timestamp()))), stop=True)
        o["days"] = (o["t"] - s.timestamp()) / 86400 if o["t"] else np.nan
        o["d100"] = (o["t100"] - s.timestamp()) / 86400 if o["t100"] else np.nan
        res.append(o)
    ends = pd.Series([o["end"] for o in res])
    pay = [o for o in res if o["end"] == "payout"]
    amax = {a: max([o["amax"].get(a, 0.0) for o in res] + [full["amax"].get(a, 0.0)]) for a in ASSETS.values()}
    row = {"book": label, "risk_pct": risk_pct, "cap_$": cap if np.isfinite(cap) else "none",
           "return_$": full["bal"] - START, "return_%": (full["bal"] / START - 1) * 100, "trades/yr": full["n"] / 5,
           "net_R": full["net_r"], "payout_%": (ends == "payout").mean() * 100,
           "asset$25_%": ends.str.startswith("asset").mean() * 100, "daily$75_%": (ends == "daily").mean() * 100,
           "trail$125_%": (ends == "trailing").mean() * 100, "open_%": (ends == "open").mean() * 100,
           "full_run_$25_days": full["hits"],
           **{f"open_loss_{a}_$": amax[a] for a in ASSETS.values()},
           "max_day_loss_$": -min(min(o["worst_day"] for o in res), full["worst_day"]),
           "best_day_$_med": np.median([o["best"] for o in pay]) if pay else np.nan,
           "d_to_+$100_med": np.nanmedian([o["d100"] for o in res]) if ends.notna().any() else np.nan,
           "d_to_payout_med": np.median([o["days"] for o in pay]) if pay else np.nan}
    by_asset = ends[ends.str.startswith("asset")].str.split().str[1].value_counts().to_dict()
    return row, by_asset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--us100-contract", type=float, default=1.0,
                    help="US100 contract size ($ per index point per 1.00 lot): check MT5 symbol spec")
    ap.add_argument("--books", default=",".join(BOOKS), help="comma list of: " + ", ".join(BOOKS))
    ap.add_argument("--profit-cap", default="", help="diagnostic only: comma list of $ daily profit caps, e.g. "
                    "14.5,18 (run on each --books book, 0.25%% and 0.35%% risk, vs uncapped)")
    ap.add_argument("--matrix", action="store_true", help="ALL7 / NO_GOLD_5 risk x daily-cap matrix with the "
                    "per-asset $25 open-loss breach checked every minute, vs the EUR+#2 0.35%% + $18 leader")
    ap.add_argument("--risks", default="0.10,0.15,0.20,0.25", help="--matrix risk %% list")
    ap.add_argument("--mc", action="store_true", help="day-level Monte Carlo (the screens' 10,000-path circular "
                    "block bootstrap) of --books at --risks, plus the EUR+#2 0.35%% leader; uncapped, fixed fractional")
    args = ap.parse_args()
    books = args.books.split(",")
    risks = [float(x) for x in args.risks.split(",")]
    if unknown := set(books) - set(BOOKS):
        ap.error(f"unknown books {sorted(unknown)}")
    contract = {"XAUUSD": 100.0, "EURUSD": 100_000.0, "USATECHIDXUSD": args.us100_contract}
    if args.mc:
        from walk_forward import load_config                                   # noqa: PLC0415
        promo = load_config()["promotion"]
        pd.set_option("display.width", 260, "display.max_columns", 30, "display.float_format", "{:.3f}".format)
        rows = []
        for book, rps in [(b, risks) for b in books] + [("EUR+#2", [0.35])]:
            tr = minute_paths(contract, BOOKS[book])
            ss = [{"t_in": g["t_in"].to_numpy(), "t_out": g["t_out"].to_numpy(),
                   "r": np.array([c[-1] for c in g["close"]]) / g["R1"].to_numpy()} for _, g in tr.groupby("name")]
            for rp in rps:
                rows.append({"risk_pct": rp, **fm.book_row(book, ss, [rp / 100] * len(ss), promo)})
        print(f"== day-level Monte Carlo, 2020-2024, uncapped fixed fractional per 1R ({fm.MC_NOTE}) ==")
        print(pd.DataFrame(rows).drop(columns="risk").to_string(index=False))
        return
    if args.matrix:
        pd.set_option("display.width", 320, "display.max_columns", 40, "display.float_format", "{:.2f}".format)
        trs = {b: minute_paths(contract, BOOKS[b]) for b in dict.fromkeys(books + ["EUR+#2"])}
        rows, why = [], []
        for book in books:
            for rp in risks:
                for cap in (np.inf, 14.5, 18.0):
                    r, b = matrix_row(trs[book], rp, cap, book)
                    rows.append(r)
                    why.append({"book": book, "risk_pct": rp, "cap_$": r["cap_$"], **b})
        r, b = matrix_row(trs["EUR+#2"], 0.35, 18.0, "EUR+#2 (leader)")
        rows.append(r)
        why.append({"book": "EUR+#2 (leader)", "risk_pct": 0.35, "cap_$": 18.0, **b})
        print("== $2,500 Alpha Direct matrix: 204 rolling Monday starts 2020-02..2023-12 + one full 2020-2024 account. "
              "Per-asset $25 (losing open positions only + 10-min chain), $75 daily and $125 trailing are checked on "
              "every M1 bar at its worst mark; first breach closes the account. Lots on the day's start balance. Starts stop at their first payout; "
              "full_run_$25_days = days the one never-stopped 2020-2024 account hit $25 on an asset. ==")
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        print("\n== which asset closed the account on a $25 breach (count of the 204 starts) ==")
        w = pd.DataFrame(why).fillna(0)
        print(w.to_string(index=False) if len(w.columns) > 3 else "no $25 per-asset breach in any cell")
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"alpha_direct_matrix_{'_'.join(books)}.csv", index=False)
        if "ALL7" not in trs:
            return
        print("\n== 0.01 min-lot distortion at $2,500 (trades per asset in ALL7, sized on $2,500) ==")
        t7 = trs["ALL7"]
        dist = []
        for rp in (0.10, 0.15):
            for a, g in t7.groupby("asset"):
                lots, over = lots_for(rp / 100 * START, g["risk_1lot"].to_numpy())
                dist.append({"risk_pct": rp, "asset": a, "trades": len(g), "min_lot_overshoot": int(over.sum()),
                             "skipped_0.01>$22": int((lots == 0).sum()),
                             "median_actual_risk_%": np.median((lots * g["risk_1lot"].to_numpy())[lots > 0]) / START * 100})
        print(pd.DataFrame(dist).to_string(index=False))
        return
    if args.profit_cap:
        caps = [np.inf] + [float(c) for c in args.profit_cap.split(",")]
        pd.set_option("display.width", 260, "display.max_columns", 30, "display.float_format", "{:.2f}".format)
        for book in books:
            tr = paths(contract, BOOKS[book])
            print(f"\n== daily profit cap diagnostic: {book}, realized checks, 204 rolling starts + one full 2020-2024 "
                  "account (cap: close all at the first M1 close where closed + floating >= cap; no new entries "
                  "until 22:01 UTC) ==")
            print(pd.DataFrame([cap_diag(tr, rp, c) for rp in (0.25, 0.35) for c in caps]).to_string(index=False))
        return
    trs = load_trades(contract)
    pd.set_option("display.width", 260, "display.max_columns", 30, "display.float_format", "{:.2f}".format)
    print(f"contract sizes: XAUUSD 100 oz, EURUSD 100,000, US100 {args.us100_contract:g} $/pt per lot; min lot 0.01, "
          f"step 0.01, max {MAX_LOT} lots; $22 safety cap for 0.01 lot; 2020-2024 trades")
    feas = [row for rp in (0.20, 0.25, 0.35) for row in feasibility(trs, rp)]
    print("\n== 1. lot rounding at $2,500 (sized on the starting balance) ==")
    print(pd.DataFrame(feas).to_string(index=False))
    weekend = {n: int(((pd.to_datetime(t["t_in"], unit="s").dt.day_of_week == 4)
                       & (t["t_out"] - t["t_in"] > 2 * 86400)).sum()) for n, t in trs.items()}
    gaps = {n: float(np.diff(np.sort(t["t_in"].to_numpy())).max() / 86400) for n, t in trs.items()}
    print(f"weekend holds: {weekend}; longest gap between trades (days): "
          + ", ".join(f"{k} {v:.0f}" for k, v in gaps.items()) + " (30-day inactivity clock)")
    rows = []
    for book in books:
        names = BOOKS[book]
        tr = pd.concat([trs[n].assign(asset=n) for n in names]).sort_values(["t_out", "t_in"]).reset_index(drop=True)
        t_in = tr["t_in"].to_numpy()
        print(f"{book}: longest gap between trades {np.diff(np.sort(t_in)).max() / 86400:.0f} days (30-day inactivity clock)")
        starts = pd.date_range("2020-02-03", "2023-12-25", freq="W-MON", tz="UTC")
        for rp in (0.20, 0.25, 0.35):
            for mode in ("realized", "conservative"):
                res = []
                for s in starts:
                    k = np.searchsorted(t_in, int(s.timestamp()))
                    out = run(tr.iloc[k:], rp, mode == "conservative")
                    out["days"] = (out["t"] - int(s.timestamp())) / 86400 if out["t"] else np.nan
                    out["d100"] = (out["t100"] - int(s.timestamp())) / 86400 if out["t100"] else np.nan
                    res.append(out)
                ends = pd.Series([o["end"] for o in res])
                pay = [o for o in res if o["end"] == "payout"]
                rows.append({"book": book, "risk_pct": rp, "checks": mode, "starts": len(res),
                             "payout_pct": (ends == "payout").mean() * 100, "daily_breach_pct": (ends == "daily").mean() * 100,
                             "trail_breach_pct": (ends == "trailing").mean() * 100, "open_pct": (ends == "open").mean() * 100,
                             "days_to_payout_med": np.median([o["days"] for o in pay]) if pay else np.nan,
                             "days_p90": np.percentile([o["days"] for o in pay], 90) if pay else np.nan,
                             "trades_to_payout_med": np.median([o["trades"] for o in pay]) if pay else np.nan,
                             "best_day_share_med": np.median([o["best_share"] for o in pay]) * 100 if pay else np.nan,
                             "best_day_$_med": np.median([o["best"] for o in pay]) if pay else np.nan,
                             "days_to_+$100_med": np.nanmedian([o["d100"] for o in res]),
                             "max_daily_loss_$": -min(o["worst_day"] for o in res),
                             **{f"worst_open_{n.split()[0]}_$": max(o["open_max"].get(n, 0.0) for o in res) for n in names}})
    print("\n== 2. Alpha Direct rules, rolling $2,500 starts every Monday 2020-02..2023-12 (run until payout-eligible "
          "at +$100 with best day <= 15%, a breach, or the data end) ==")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feas).to_csv(OUT / "alpha_direct_lots.csv", index=False)
    df.to_csv(OUT / "alpha_direct_rules.csv", index=False)


if __name__ == "__main__":
    main()
