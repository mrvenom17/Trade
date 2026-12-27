"""Stage 2 meta-label test on NAS100 Noise-Area band+VWAP L/S, 2020-2024 only (2025+ refused). Read-only.

    PYTHONPATH=python:research python research/ml_noise_area.py

Events: the 1,091 raw Noise-Area trades (nas100_noise_area.py: real Dukascopy spread, $0 commission).
Label: net R > 0. Walk-forward: rolling 24- or 36-month train, 1-month test, 24 h purge + embargo
(walk_forward.fold_masks). Models: logreg L2-CV+Platt (ml_stage2) and lightgbm (config/research.json lgbm).
Take a trade when p > the fold's training win rate (no tuned threshold). No spread features.
Causal features, all known at the decision bar's close (1 vol = the 14-session daily std, as 1R):
  slot        decision index 0..11 (10:00 .. 15:30 ET)
  band_dist   distance beyond the noise band in the trade's direction, in vol x price
  vwap_dist   distance from session VWAP in the trade's direction, in vol x price
  vol_regime  log(vol / median vol of the prior 60 sessions)
  prev_ret    previous session's close-to-close return x side, in vol
  gap         today's open vs the previous 16:00 close x side, in vol
  side        +1 long / -1 short
Rows compare on the 36-month window's test span (both windows) and on the 24-month window's own span,
each against taking every raw signal on the same months. Book: 0.25% per 1R (five_market_atr_screen.combine),
MC = its day-level block bootstrap. Two windows x two models: multiple testing; Noise-Area itself was found
on the same 2020-2024 data, so none of this is clean out-of-sample.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import five_market_atr_screen as fm
from backtest import DATA, auc, load_config, profit_factor, windows
from ml_stage2 import MODELS
from msle.features import trading_day_ids
from msle.strategies.noise_area import Params, levels, positions, trades
from nas100_noise_area import YEARS, grids, load, pnl, trade_frame
from walk_forward import OUT, fold_masks, frame

NAMES = ("slot", "band_dist", "vwap_dist", "vol_regime", "prev_ret", "gap", "side")
RISK = 0.0025


def features(lv, tr) -> np.ndarray:
    d, j, s = tr[:, 0], tr[:, 1], tr[:, 3].astype(float)
    vol = lv["vol"]
    px = lv["price"][d, j]
    band = np.where(s > 0, px - lv["upper"][d, j], lv["lower"][d, j] - px)
    med = np.array([np.nanmedian(vol[max(0, k - 60):k]) if k else np.nan for k in range(len(vol))])
    c16 = lv["close16"]
    prev = np.r_[np.nan, np.nan, c16[1:-1] / c16[:-2] - 1]             # session d-1 vs d-2
    gap = np.r_[np.nan, lv["open"][1:] / c16[:-1] - 1]
    v = vol[d]
    return np.c_[j, band / (v * px), s * (px - lv["vwap"][d, j]) / (v * px), np.log(v / med[d]),
                 s * prev[d] / v, s * gap[d] / v, s]


def wfo(X, y, t0, t1, make, train, cfg):
    prob, base = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for tr0, te0, te1 in windows(int(t0.min()), int(t0.max()), train, "1mo"):
        tr, te = fold_masks(t0, t1, tr0, te0, te1, 24 * 3600)
        if not te.any() or len(np.unique(y[tr])) < 2:
            continue
        m = make(cfg).fit(frame(X[tr], NAMES), y[tr])
        prob[te], base[te] = m.predict_proba(frame(X[te], NAMES))[:, 1], y[tr].mean()
    return prob, base


def row(label, take, tested, r, y, prob, base, t0, t1, promo) -> dict:
    rr = r[take]
    n = len(rr)
    c = fm.combine([{"t_in": t0[take], "t_out": t1[take], "r": rr}], RISK)
    mc = fm.mc_days(c, promo)
    ok, why = fm.gate(mc, promo)
    out = {"model": label, "signals": int(tested.sum()), "taken": n, "net_R": rr.mean(),
           "t": rr.mean() / (rr.std(ddof=1) / np.sqrt(n)), "pf": profit_factor(rr), "sum_R": rr.sum(),
           "skipped_R": r[tested & ~take].mean() if (tested & ~take).any() else np.nan,
           "total_pct": c["total_pct"], "mdd_pct": c["mdd_pct"], "mdd95": mc["mdd95_pct"], "sharpe_ann": c["sharpe"],
           "sharpe_p5": mc["sharpe_p5"], "gate": "PASS" if ok else "fail: " + "; ".join(why)}
    if np.isfinite(prob[tested]).all():
        yt, pt = y[tested].astype(float), prob[tested]
        out.update(auc=auc(yt, pt), brier_skill=1 - ((pt - yt) ** 2).mean() / ((base[tested] - yt) ** 2).mean())
    yr = t0[take].astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
    out.update({f"R_{yy}": rr[yr == yy].mean() if (yr == yy).any() else np.nan for yy in (2022, 2023, 2024)})
    return out


def main():
    warnings.filterwarnings("ignore", message=".*scoring.*")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)      # lbfgs on the strongest-L2 CV fits
    warnings.filterwarnings("ignore", message="All-NaN slice")         # vol warm-up rows (dropped below)
    m1 = load([DATA / f"usatechidxusd_m1_{yy}.parquet" for yy in YEARS])     # refuses 2025+ bars
    ts, col, gm, gb, ga = grids(m1)
    p = Params(vwap_entry=True)
    lv = levels(gm, p)
    tr = trades(positions(lv, p))
    tr = tr[np.isfinite(lv["vol"][tr[:, 0]])]
    f = trade_frame(gm, gb, ga, lv, tr)
    px, _ = pnl(f, "real")
    r, t0, t1 = px / f["R"], f["t_in"], f["t_out"]
    assert t1.max() < 1735689600, "2025+ must stay sealed"
    X, y = features(lv, tr), (r > 0).astype(int)
    ok = np.isfinite(X).all(1)
    print(f"{len(r)} Noise-Area band+VWAP L/S trades ({r.mean():+.4f}R, win {y.mean():.3f}); "
          f"{(~ok).sum()} without full features (dropped); features {', '.join(NAMES)}")
    X, y, r, t0, t1 = X[ok], y[ok], r[ok], t0[ok], t1[ok]
    cfg, promo = load_config(), load_config()["promotion"]
    common = windows(int(t0.min()), int(t0.max()), "36mo", "1mo")[0][1]
    print(f"common test span from {np.datetime64(common, 's').astype('datetime64[D]')} (first 36-month test month); "
          f"risk {RISK * 100:.2f}% per 1R; {fm.MC_NOTE}")
    rows = []
    models = {"logreg L2-CV+Platt": MODELS["logreg L2-CV+Platt"], "lightgbm": MODELS["lightgbm"]}
    res = {(w, m): wfo(X, y, t0, t1, mk, w, cfg) for w in ("24mo", "36mo") for m, mk in models.items()}
    for span, start, ws in (("common 2023-24", common, ("24mo", "36mo")), ("24mo own", None, ("24mo",))):
        first = True
        for w in ws:
            for m in models:
                prob, base = res[(w, m)]
                tested = np.isfinite(prob) & (t0 >= (start or 0))
                if first:
                    rows.append({"span": span, "window": "-", **row("every raw signal", tested, tested, r, y,
                                                                   np.full(len(r), np.nan), base, t0, t1, promo)})
                    first = False
                take = tested & (np.nan_to_num(prob) > base)
                rows.append({"span": span, "window": w, **row(m, take, tested, r, y, prob, base, t0, t1, promo)})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    print(df.drop(columns=["gate"]).to_string(index=False))
    print(df[["span", "window", "model", "gate"]].to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "ml_noise_area.csv", index=False)


if __name__ == "__main__":
    main()
