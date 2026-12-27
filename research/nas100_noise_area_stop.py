"""Noise-Area band+VWAP L/S with a hard broker stop at k x 1R, 2020-2024 (2025+ refused). Read-only.

    PYTHONPATH=python:research python research/nas100_noise_area_stop.py

1R = the previous 14 sessions' daily close-to-close std x entry mid (as nas100_noise_area.py). Entry and the
normal exit as there (M1 opens, buy at ask / sell at bid). Stop: long sells at the bid when bid low <= entry - kR,
short buys at the ask when ask high >= entry + kR, filled at the stop or at the bar's open if it gapped through.
The entry bar counts. After a stop the rule is flat until its next signal (later trades unchanged).
Book: fixed fractional per 1R through five_market_atr_screen.combine; MC = its day-level block bootstrap.
"""
import numpy as np

import five_market_atr_screen as fm
from backtest import DATA, load_config, profit_factor
from msle.features import trading_day_ids
from msle.strategies.noise_area import Params, levels, positions, trades
from nas100_noise_area import YEARS, grids, load, pnl, trade_frame


def stopped(f, ts, col, k):
    """Net R per trade with a k x R hard stop (k = inf: none), and whether the stop hit."""
    px, _ = pnl(f, "real")
    r = px / f["R"]
    if not np.isfinite(k):
        return r, np.zeros(len(r), bool)
    hit = np.zeros(len(r), bool)
    i0, i1 = np.searchsorted(ts, f["t_in"]), np.searchsorted(ts, f["t_out"])
    for j in range(len(r)):
        s, sl = slice(i0[j], i1[j]), k * f["R"][j]
        if f["s"][j] > 0:
            e = f["ai"][j]
            m = np.flatnonzero(col["bid_l"][s] <= e - sl)
            if len(m):
                hit[j], r[j] = True, (min(e - sl, col["bid_o"][i0[j] + m[0]]) - e) / f["R"][j]
        else:
            e = f["bi"][j]
            m = np.flatnonzero(col["ask_h"][s] >= e + sl)
            if len(m):
                hit[j], r[j] = True, (e - max(e + sl, col["ask_o"][i0[j] + m[0]])) / f["R"][j]
    return r, hit


def main():
    m1 = load([DATA / f"usatechidxusd_m1_{y}.parquet" for y in YEARS])
    ts, col, gm, gb, ga = grids(m1)
    p = Params(vwap_entry=True)
    lv = levels(gm, Params())
    tr = trades(positions(levels(gm, p), p))
    tr = tr[np.isfinite(lv["vol"][tr[:, 0]])]
    f = trade_frame(gm, gb, ga, lv, tr)
    promo = load_config()["promotion"]
    day = trading_day_ids(f["t_in"])
    print(f"Noise-Area band+VWAP L/S: {len(f['s'])} trades, 2020-2024, real Dukascopy spread, $0 commission")
    hdr = (f"{'hard stop':>9} {'risk':>5} {'net R':>7} {'t':>5} {'PF':>5} {'stops':>5} {'worst trade':>11} "
           f"{'worst day R':>11} {'worst day %':>11} {'total %':>8} {'MDD %':>6} {'MDD95 %':>7} {'RoR':>5} {'Sh p5':>6} gate")
    i0, i1 = np.searchsorted(ts, f["t_in"]), np.searchsorted(ts, f["t_out"])
    mae = np.array([(f["ai"][j] - col["bid_l"][i0[j]:i1[j]].min() if f["s"][j] > 0
                     else col["ask_h"][i0[j]:i1[j]].max() - f["bi"][j]) / f["R"][j] for j in range(len(f["s"]))])
    print("max adverse excursion in R, p50 / p90 / p99 / max: " + " / ".join(f"{x:.2f}" for x in
                                                                          np.percentile(mae, [50, 90, 99, 100])))
    print(hdr)
    for k in (np.inf, 2.0, 1.5, 1.0):
        r, hit = stopped(f, ts, col, k)
        wd = np.bincount(day - day.min(), weights=r).min()
        for risk in (0.0025, 0.0050):
            c = fm.combine([{"t_in": f["t_in"], "t_out": f["t_out"], "r": r}], risk)
            mc = fm.mc_days(c, promo)
            ok, why = fm.gate(mc, promo)
            print(f"{'none' if not np.isfinite(k) else f'{k:.1f}R':>9} {risk * 100:5.2f} {r.mean():+7.3f} "
                  f"{r.mean() / (r.std(ddof=1) / np.sqrt(len(r))):5.2f} {profit_factor(r):5.2f} {hit.sum():5d} "
                  f"{r.min():+11.2f} {wd:+11.2f} {c['worst_day_pct']:+11.2f} {c['total_pct']:+8.1f} {c['mdd_pct']:6.2f} "
                  f"{mc['mdd95_pct']:7.2f} {mc['ror']:5.3f} {mc['sharpe_p5']:6.2f} {'PASS' if ok else 'fail: ' + '; '.join(why)}")


if __name__ == "__main__":
    main()
