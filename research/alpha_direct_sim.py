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
           "#2 US100": ("five_market__usatechidxusd__2_nas100_open_mom", "USATECHIDXUSD", None)}
BOOKS = {"lead B": ("#1 XAU", "#4 EUR", "NA US100"), "backup": ("#1 XAU", "#4 EUR", "#2 US100"),
         "EUR+NA": ("#4 EUR", "NA US100"), "EUR+#2": ("#4 EUR", "#2 US100")}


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--us100-contract", type=float, default=1.0,
                    help="US100 contract size ($ per index point per 1.00 lot): check MT5 symbol spec")
    ap.add_argument("--books", default=",".join(BOOKS), help="comma list of: " + ", ".join(BOOKS))
    args = ap.parse_args()
    books = args.books.split(",")
    if unknown := set(books) - set(BOOKS):
        ap.error(f"unknown books {sorted(unknown)}")
    contract = {"XAUUSD": 100.0, "EURUSD": 100_000.0, "USATECHIDXUSD": args.us100_contract}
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
