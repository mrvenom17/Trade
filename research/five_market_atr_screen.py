"""Five locked intraday ATR rules, one per market, 2020-2024 only (2025+ refused). Rules only, no ML. Read-only.

    PYTHONPATH=python:research python research/five_market_atr_screen.py [--controls 500]

Clock: America/New_York, DST-aware per day. NY day D runs 17:00 ET (D-1) -> 17:00 ET (D); "prev eve" = D-1.
Daily ATR(14): daily mid OHLC on 17:00-17:00 NY days, TR = max(H, prevC) - min(L, prevC), ATR(D) = mean TR of the
14 completed NY days before D (rolling(14).mean().shift(1): day D's own range never enters).
Signals on mid prices; fills on bid/ask (screen_kit): market entries at the bar's ask (buy) / bid (sell). At most one
trade per market per NY day, no target, no trailing, fixed stop or the exit time. 0.5% risk per trade
(R = stop distance), continuous account (simulate_account; 8% floor off).

  1 xau_ny_mom         move = mid(02:00 ET) - mid(20:00 ET prev eve); |move| > 0.20 ATR -> market at 02:00 in its
                       direction; stop 0.5 ATR from the fill; exit 12:00 ET.
  2 nas100_open_mom    the same with 09:00 / 10:00 ET, exit 15:30 ET. NYSE holidays and 13:00 early closes skipped
                       (the CFD stops quoting at 13:00 on them).
  3 usdjpy_brk_long    range = mid high/low of 19:00 ET prev eve - 02:00 ET; first 5M close 03:00-06:00 ET above
                       the high -> buy at the next open (a close below the low first cancels the day); stop
                       0.5 x range below the fill; exit 16:00 ET.
  4 eurusd_fade_short  ref = last mid close before 17:00 ET prev eve; first 15M close 19:00 ET prev eve - 02:00 ET
                       above ref + 0.25 ATR -> sell at the next open (below ref - 0.25 ATR first cancels); stop
                       0.5 ATR above the fill; exit 11:00 ET.
  5 wti_sma_short      SMA4 = mean of the last 4 completed 15M closes including the bar just closed (standard SMA;
                       my call); first 15M close 03:00-08:00 ET below SMA4 - 0.20 ATR -> sell at the next open
                       (above SMA4 + 0.20 ATR first cancels); stop 0.5 ATR above the fill; exit 16:00 ET.

Costs (FundingPips): XAUUSD 0.25 spread + $5/lot (100 oz); EURUSD 0.15 pip + $5/lot (100k); both bid-only history,
so ask = bid + the spread. USATECHIDXUSD real bid/ask, $0; USDJPY real bid/ask + $5/lot (5e-5 x price per unit);
LIGHTCMDUSD real bid/ask, $0 (contract 100 bbl). Stress: 1.5x spread (around mid) and 1.5x commission.
A time exit whose first bar after the exit time is > 15 min late (market closed) drops the trade (count printed).

Per rule: trades, win, gross / net R, t, one-sided p, Benjamini-Hochberg q over the rules that ran, PF, continuous
MDD, positive years, net R at 1.5x, total and without the 10 best trades, 10,000-path block-bootstrap Monte Carlo
(MDD95, RoR at -8%, Sharpe p5, the promotion gate), a 500-draw random-direction control (same times, stop distance
and exit), long/short split (#1, #2), a same-direction time-only benchmark over the same window (#3 buy 03:00,
#4 sell 19:00 prev eve, #5 sell 03:00; same stop rule and exit, every eligible day) and the symbol's buy-and-hold.
"""
import argparse
import dataclasses
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
import pandas as pd

import screen_kit as sk
from backtest import DATA, load_config, load_m1, simulate_account
from monte_carlo import gate, simulate, trades_per_year
from msle.config import load_risk
from msle.features import NY, trading_day_ids
from msle.strategies.noise_area import nyse_closed
from walk_forward import OUT

YEARS = range(2020, 2025)
FIXED_SPREAD = {"XAUUSD": 0.25, "EURUSD": 0.15e-4}          # FundingPips spread on bid-only history
COMM = {"XAUUSD": 0.05, "EURUSD": 0.5e-4, "USATECHIDXUSD": 0.0, "LIGHTCMDUSD": 0.0}   # per unit, round trip
COMM_JPY = 5.0 / 100_000                                      # x price
UNIT = {"XAUUSD": (1, "$"), "EURUSD": (1e4, "pip"), "USATECHIDXUSD": (1, "pt"), "USDJPY": (100, "pip"),
        "LIGHTCMDUSD": (1, "$")}
LATE = 900


def load(sym: str) -> dict | None:
    paths = [DATA / f"{sym.lower()}_m1_{y}.parquet" for y in YEARS]
    if missing := [p.name for p in paths if not p.exists()]:
        return {"missing": missing}
    if sym not in FIXED_SPREAD:
        return sk.load_bid_ask(paths)
    m1 = load_m1(paths)
    assert m1["ts"].max() < datetime(2025, 1, 1, tzinfo=UTC), "2025+ must stay sealed"
    a = {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64), "volume": m1["volume"].to_numpy()}
    for x in "ohlc":
        a[f"bid_{x}"] = m1[f"bid_{x}"].to_numpy().astype(np.float64)
        a[f"ask_{x}"] = a[f"bid_{x}"] + FIXED_SPREAD[sym]
    return a


def mids(a):
    return {x: (a[f"bid_{x}"] + a[f"ask_{x}"]) / 2 for x in "ohlc"}


def daily_atr(ts, m, n=14) -> tuple[np.ndarray, np.ndarray]:
    """(NY day ids, ATR(n) per day from the n completed days before it)."""
    day = trading_day_ids(ts)
    df = pd.DataFrame({"d": day, "h": m["h"], "l": m["l"], "c": m["c"]}).groupby("d").agg(
        h=("h", "max"), l=("l", "min"), c=("c", "last"))
    pc = df["c"].shift(1)
    tr = np.maximum(df["h"], pc) - np.minimum(df["l"], pc)
    return df.index.to_numpy(), tr.rolling(n).mean().shift(1).to_numpy()


def morning(day_id) -> date:
    """Calendar date of the morning of NY day `day_id` (the day that starts 17:00 the evening before)."""
    return date(1970, 1, 1) + timedelta(days=int(day_id) + 1)


def et(days, hh, mm=0, prev=False) -> np.ndarray:
    """UTC epoch seconds of hh:mm ET on each NY day's morning date (prev: the evening before)."""
    return np.array([int(datetime.combine(morning(d) - timedelta(days=prev), time(hh, mm), NY).timestamp())
                     for d in days], dtype=np.int64)


def at(ts, t, tol=300) -> np.ndarray:
    """Index of the first M1 bar at/after t, -1 if none within tol seconds."""
    j = np.minimum(np.searchsorted(ts, t), len(ts) - 1)
    return np.where((ts[j] >= t) & (ts[j] - t <= tol), j, -1)


def closes(ts, c, t0, n, w) -> np.ndarray:
    """(days x n) closes of the w-minute bars starting at t0 (last M1 close inside each; NaN if empty)."""
    start = t0[:, None] + np.arange(n) * w * 60
    j = np.searchsorted(ts, start + w * 60) - 1
    ok = (j >= 0) & (ts[np.maximum(j, 0)] >= start)
    return np.where(ok, c[np.maximum(j, 0)], np.nan)


def first_cross(c, up, lo) -> tuple[np.ndarray, np.ndarray]:
    """Per row: first column with c > up (+1) or c < lo (-1); (-1, 0) if none. up / lo broadcast to c."""
    hit_u, hit_l = c > up, c < lo
    any_ = hit_u | hit_l
    k = np.where(any_.any(1), any_.argmax(1), -1)
    s = np.where(k >= 0, np.where(hit_u[np.arange(len(c)), np.maximum(k, 0)], 1, -1), 0)
    return k, s


def market(a, j, side, stop_dist, deadline):
    """Market trades at bar j (side +1 ask / -1 bid fill); absolute stop stop_dist from that fill."""
    fill = np.where(side > 0, a["ask_o"][j], a["bid_o"][j])
    return sk.trades(a["ts"][j], side, fill - side * stop_dist, deadline=deadline)


def momentum(a, days, atr, ref_t, chk_t, exit_t):
    """Rules 1 / 2: build for price arrays a."""
    m = mids(a)
    jr, jc = at(a["ts"], ref_t), at(a["ts"], chk_t)
    ok = (jr >= 0) & (jc >= 0) & np.isfinite(atr)
    move = np.where(ok, m["o"][jc] - m["o"][jr], 0.0)
    side = np.where(move > 0.2 * atr, 1, np.where(move < -0.2 * atr, -1, 0))
    d = np.flatnonzero(ok & (side != 0))
    return market(a, jc[d], side[d], 0.5 * atr[d], exit_t[d])


def breakout(a, days, atr, sym, bench=False):
    """Rules 3-5 (sym picks the rule); bench: the same-direction time-only benchmark."""
    m, ts = mids(a), a["ts"]
    if sym == "USDJPY":
        r0, r1 = et(days, 19, prev=True), et(days, 2)
        i0, i1 = np.searchsorted(ts, r0), np.searchsorted(ts, r1)
        hi = np.array([m["h"][x:y].max() if y > x else np.nan for x, y in zip(i0, i1)])
        lo = np.array([m["l"][x:y].min() if y > x else np.nan for x, y in zip(i0, i1)])
        t0, n, w, side, exit_t = et(days, 3), 36, 5, 1, et(days, 16)
        stop = 0.5 * (hi - lo)
        c = closes(ts, m["c"], t0, n, w)
        k, s = first_cross(c, hi[:, None], lo[:, None])
        trig = s == 1
    elif sym == "EURUSD":
        jref = np.searchsorted(ts, et(days, 17, prev=True)) - 1
        ref = np.where(jref >= 0, m["c"][np.maximum(jref, 0)], np.nan)
        t0, n, w, side, exit_t = et(days, 19, prev=True), 28, 15, -1, et(days, 11)
        stop = 0.5 * atr
        c = closes(ts, m["c"], t0, n, w)
        k, s = first_cross(c, (ref + 0.25 * atr)[:, None], (ref - 0.25 * atr)[:, None])
        trig = s == 1
    else:                                       # LIGHTCMDUSD
        t0, n, w, side, exit_t = et(days, 3), 20, 15, -1, et(days, 16)
        stop = 0.5 * atr
        c = closes(ts, m["c"], t0 - 3 * 900, n + 3, w)
        sma = pd.DataFrame(c.T).rolling(4).mean().to_numpy().T[:, 3:]
        c = c[:, 3:]
        k, s = first_cross(c, sma + 0.2 * atr[:, None], sma - 0.2 * atr[:, None])
        trig = s == -1
    good = np.isfinite(stop) & (stop > 0)
    if bench:
        j = at(ts, t0)
        d = np.flatnonzero(good & (j >= 0))
        return market(a, j[d], np.full(len(d), side), stop[d], exit_t[d])
    j = at(ts, t0 + (k + 1) * w * 60)
    d = np.flatnonzero(good & trig & (j >= 0))
    return market(a, j[d], np.full(len(d), side), stop[d], exit_t[d])


RULES = {"XAUUSD": "1 xau_ny_mom", "USATECHIDXUSD": "2 nas100_open_mom", "USDJPY": "3 usdjpy_brk_long",
         "EURUSD": "4 eurusd_fade_short", "LIGHTCMDUSD": "5 wti_sma_short"}


def builder(sym, days, atr):
    if sym == "XAUUSD":
        return lambda a, bench=False: momentum(a, days, atr, et(days, 20, prev=True), et(days, 2), et(days, 12))
    if sym == "USATECHIDXUSD":
        return lambda a, bench=False: momentum(a, days, atr, et(days, 9), et(days, 10), et(days, 15, 30))
    return lambda a, bench=False: breakout(a, days, atr, sym, bench)


def drop_closed(tr, a, comm):
    """Drop trades whose time exit lands > LATE after the deadline (no market at the exit time)."""
    res = sk.run(tr, a, comm(tr))
    late = np.zeros(len(tr["t"]), bool)
    late[np.flatnonzero(res["ok"])] = (res["why"] == 0) & (res["t_out"] - tr["deadline"][res["ok"]] > LATE)
    return sk.subset(tr, ~late), int(late.sum())


def evaluate(name, tr, a, comm, L, promo, rng, draws) -> dict:
    res = sk.run(tr, a, comm(tr))
    row = {"rule": name, **sk.metrics(res, L, YEARS)}
    if row["trades"] < 3:
        return row
    taken, ret = simulate_account(res["t_in"], res["t_out"], trading_day_ids(res["t_in"]), res["r"], res["comm_r"],
                                  np.full(len(res["r"]), np.nan), L, 1.0)
    mc = simulate(ret, trades_per_year(res["t_in"][taken]), promo["mc_iterations"], promo["block_len"],
                  promo["ruin_pct"], promo["mc_seed"])
    ok, why = gate(mc, promo)
    row.update(gross_R=sk.run(tr, sk.mid_only(a))["r"].mean(),
               mdd95=mc.get("mdd95_pct", np.nan), ror=mc.get("ror", np.nan), sharpe_p5=mc.get("sharpe_p5", np.nan),
               gate="PASS" if ok else "fail: " + "; ".join(why))
    row["ctrl_R"], row["p_ctrl"] = sk.random_direction(res, tr, a, comm(tr)[res["ok"]], rng, draws)
    row["avg_stop"] = res["R"].mean()
    for s, lab in ((1, "long"), (-1, "short")):
        r = res["r"][res["side"] == s]
        row[f"{lab}_n"], row[f"{lab}_R"] = len(r), r.mean() if len(r) else np.nan
        row[f"{lab}_t"] = r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 2 else np.nan
    return row


def stream(sym, a=None) -> dict:
    """Base-cost resolved trades of a market's rule (as in the screen), with its NY day ids."""
    a = a or load(sym)
    days, atr = daily_atr(a["ts"], mids(a))
    keep = np.array([morning(d).year in YEARS for d in days])
    tr, _ = drop_closed(builder(sym, days[keep], atr[keep])(a), a, lambda t: np.full(len(t["t"]), COMM[sym]))
    res = sk.run(tr, a, COMM[sym])
    res["day"] = trading_day_ids(res["t_in"])
    return res


def combine(streams, risk) -> dict:
    """Fixed-fractional portfolio: each trade risks `risk` of equity at its entry, P&L booked at its exit;
    positions of different rules may overlap. No daily cap / tilt (raw exposure). ponytail: realized equity
    only, no floating P&L (a stop bounds each trade at about -1R; gaps beyond it show in r)."""
    ev = sorted((t_out, t_in, r) for s in streams for t_in, t_out, r in zip(s["t_in"], s["t_out"], s["r"]))
    eq, pts, rets = 1.0, [], []
    for t_out, t_in, r in ev:
        rets.append(risk * r)
        eq *= 1 + risk * r          # ponytail: sized on equity at exit, not entry; differs by < risk^2 per overlap
        pts.append((t_out, eq))
    t, e = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    day = trading_day_ids(t)
    curve = np.r_[1.0, e]
    peak = np.maximum.accumulate(curve)
    start = {}
    prev = 1.0
    worst_day, daily = 0.0, {}
    for d, x in zip(day, e):
        start.setdefault(d, prev)
        worst_day = min(worst_day, x / start[d] - 1)        # intraday worst on realized equity
        daily[d] = x / start[d] - 1
        prev = x
    all_days = np.arange(day.min(), day.max() + 1)
    dr = np.array([daily.get(d, 0.0) for d in all_days])
    wk = np.array([morning(d).weekday() < 5 for d in all_days])
    dr = dr[wk]
    return {"rets": np.array(rets), "t": t, "total_pct": (e[-1] - 1) * 100, "mdd_pct": ((1 - curve / peak).max()) * 100,
            "worst_day_pct": worst_day * 100, "sharpe": dr.mean() / dr.std(ddof=1) * np.sqrt(252)}


def portfolio(promo):
    """Read-only: #1 xau_ny_mom + #4 eurusd_fade_short, 2020-2024, rules unchanged."""
    xa, ea = load("XAUUSD"), load("EURUSD")
    x, e = stream("XAUUSD", xa), stream("EURUSD", ea)
    print(f"#1 xau_ny_mom {len(x['r'])} trades, #4 eurusd_fade_short {len(e['r'])} trades (base cost)")
    days = np.union1d(x["day"], e["day"])
    rx, re_ = (pd.Series(s["r"], index=s["day"]).groupby(level=0).sum().reindex(days, fill_value=0.0).to_numpy()
               for s in (x, e))
    print(f"daily R correlation, all {len(days)} days with a trade in either: {np.corrcoef(rx, re_)[0, 1]:+.3f}")
    both = np.intersect1d(x["day"], e["day"])
    bx = pd.Series(x["r"], index=x["day"]).loc[both].to_numpy()
    be = pd.Series(e["r"], index=e["day"]).loc[both].to_numpy()
    sx = pd.Series(x["side"], index=x["day"]).loc[both].to_numpy()
    xi = {d: (a_, b_) for d, a_, b_ in zip(x["day"], x["t_in"], x["t_out"])}
    ei = {d: (a_, b_) for d, a_, b_ in zip(e["day"], e["t_in"], e["t_out"])}
    ov = np.array([max(xi[d][0], ei[d][0]) < min(xi[d][1], ei[d][1]) for d in both])
    # USD exposure: XAU long = short USD; EUR short = long USD. Same USD sign <=> XAU short with the EUR short.
    same = sx < 0
    print(f"days both traded: {len(both)}; positions open at the same time on {ov.sum()}")
    for lab, m in (("all both-days", np.ones(len(both), bool)), ("overlapping", ov),
                   ("overlap, same USD side (XAU short + EUR short = 2x long USD)", ov & same),
                   ("overlap, opposite USD side (XAU long + EUR short, offsetting)", ov & ~same)):
        if m.sum() > 2:
            c = np.corrcoef(bx[m], be[m])[0, 1]
            print(f"  {lab:64s} n {m.sum():3d}  corr {c:+.3f}  mean R #1 {bx[m].mean():+.3f}  #4 {be[m].mean():+.3f}  "
                  f"sum {(bx[m] + be[m]).mean():+.3f}  both lost {((bx[m] < 0) & (be[m] < 0)).mean():.0%}  "
                  f"worst day sum {(bx[m] + be[m]).min():+.2f}R")
    rows = []
    for risk in (0.0025, 0.0030, 0.0035, 0.0050):
        for lab, ss in (("#1 alone", [x]), ("#4 alone", [e]), ("#1 + #4", [x, e])):
            c = combine(ss, risk)
            mc = simulate(c["rets"], trades_per_year(c["t"]), promo["mc_iterations"], promo["block_len"],
                          promo["ruin_pct"], promo["mc_seed"])
            ok, why = gate(mc, promo)
            rows.append({"risk_pct": risk * 100, "book": lab, "trades_yr": trades_per_year(c["t"]),
                         "total_pct": c["total_pct"], "sharpe_ann": c["sharpe"], "worst_day_pct": c["worst_day_pct"],
                         "fp_4pct_daily": "ok" if c["worst_day_pct"] > -4 else "BREACH", "mdd_pct": c["mdd_pct"],
                         "mdd95": mc["mdd95_pct"], "ror": mc["ror"], "sharpe_p5": mc["sharpe_p5"],
                         "gate": "PASS" if ok else "fail: " + "; ".join(why)})
    pd.set_option("display.width", 260, "display.max_columns", 30, "display.float_format", "{:.3f}".format,
                  "display.max_colwidth", 60)
    print("\nportfolio (fixed fractional, overlapping positions allowed, no daily cap; MC: 10,000 block-bootstrap "
          "paths of the per-trade returns, ruin = -8%)")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\n#4 eurusd_fade_short at wider all-in Asian-session costs (spread + 0.5 pip commission; rules unchanged)")
    for all_in in (0.65, 1.0, 1.5, 2.0, 2.5):
        sp = (all_in - 0.5) * 1e-4
        b = {**ea, **{f"ask_{k}": ea[f"bid_{k}"] + sp for k in "ohlc"}}
        days, atr = daily_atr(b["ts"], mids(b))
        keep = np.array([morning(d).year in YEARS for d in days])
        tr, _ = drop_closed(builder("EURUSD", days[keep], atr[keep])(b), b, lambda t: np.full(len(t["t"]), 0.5e-4))
        r = sk.run(tr, b, 0.5e-4)["r"]
        print(f"  all-in {all_in:.2f} pip: {len(r)} trades  net {r.mean():+.3f}R  t {r.mean() / (r.std(ddof=1) / np.sqrt(len(r))):+.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "five_market_portfolio.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controls", type=int, default=500)
    ap.add_argument("--portfolio", action="store_true", help="read-only #1 + #4 correlation / portfolio diagnostic")
    args = ap.parse_args()
    if args.portfolio:
        return portfolio(load_config()["promotion"])
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    promo = load_config()["promotion"]
    rng = np.random.default_rng(7)
    rows, waiting = [], []
    for sym, name in RULES.items():
        a = load(sym)
        if "missing" in a:
            waiting.append(f"{sym} ({name}): missing {', '.join(a['missing'])}")
            continue
        m = mids(a)
        days, atr = daily_atr(a["ts"], m)
        keep = np.array([morning(d).year in YEARS for d in days])
        if sym == "USATECHIDXUSD":
            hol, early = nyse_closed(2020, 2024)
            keep &= np.array([morning(d) not in hol | early for d in days])
        days, atr = days[keep], atr[keep]
        build = builder(sym, days, atr)

        def comm(tr, k=1.0, sym=sym, a=a):
            if sym == "USDJPY":
                return k * COMM_JPY * a["bid_o"][np.minimum(np.searchsorted(a["ts"], tr["t"]), len(a["ts"]) - 1)]
            return np.full(len(tr["t"]), k * COMM[sym])

        mult, unit = UNIT[sym]
        bh = (a["bid_o"][-1] / a["ask_o"][0] - 1) * 100
        print(f"{sym}: {len(a['ts']):,} M1 bars; {len(days)} NY days; median ATR(14) "
              f"{np.nanmedian(atr) * mult:.2f} {unit}; buy-and-hold {bh:+.1f}%", flush=True)
        variants = [(name, False)] + ([(f"  bench: same-direction time-only", True)] if sym in
                                      ("USDJPY", "EURUSD", "LIGHTCMDUSD") else [])
        for label, bench in variants:
            tr, n_late = drop_closed(build(a, bench), a, comm)
            row = evaluate(label, tr, a, comm, L, promo, rng, args.controls)
            sk.export_res(sk.slug("five_market", sym, name if not bench else f"{name} bench time-only"),
                          f"{name} (bench: same-direction time-only)" if bench else name, sym,
                          "five_market_atr_screen", tr, a, comm(tr))
            row.update(symbol=sym, family=not bench, dropped_closed=n_late, bh_pct=bh,
                       avg_stop=row.get("avg_stop", np.nan) * mult, unit=unit)
            if row["trades"] >= 3:
                w = sk.widen(a, 1.5)
                tr_w, _ = drop_closed(build(w, bench), w, lambda t: comm(t, 1.5))
                row["net_R 1.5x"] = sk.run(tr_w, w, comm(tr_w, 1.5))["r"].mean()
            rows.append(row)
    df = pd.DataFrame(rows)
    fam = df["family"] & df["p"].notna()
    df.loc[fam, "q_BH"] = sk.bh_q(df.loc[fam, "p"])
    pd.set_option("display.width", 320, "display.max_columns", 50, "display.float_format", "{:.3f}".format,
                  "display.max_colwidth", 80)
    print(f"\n== Five-market ATR rules, 2020-2024 (q_BH over the {int(fam.sum())} rules that ran) ==")
    main_cols = ["symbol", "rule", "trades", "win", "gross_R", "net_R", "t", "p", "q_BH", "pf", "mdd_pct", "pos_yrs",
                 "net_R 1.5x", "total_pct", "excl_top10_pct", "mdd95", "ror", "sharpe_p5", "ctrl_R", "p_ctrl",
                 "stop_hit", "avg_stop", "unit", "dropped_closed"]
    print(df[[c for c in main_cols if c in df]].to_string(index=False))
    print("\nlong / short split")
    print(df[["symbol", "rule", "long_n", "long_R", "long_t", "short_n", "short_R", "short_t"]].to_string(index=False))
    print("\nnet R by year")
    print(df[["symbol", "rule", *[f"ev_{y}" for y in YEARS]]].to_string(index=False))
    print("\nMonte Carlo gate")
    print(df[["symbol", "rule", "gate"]].to_string(index=False))
    for w in waiting:
        print(f"waiting for data: {w}")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "five_market_atr_screen.csv", index=False)


if __name__ == "__main__":
    main()
