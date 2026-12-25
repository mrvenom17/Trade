"""Stage 2 experiment: longer training windows, no spread_atr, calibration, tree models. Read-only.

    python research/ml_stage2.py [--data ...] [--windows 24mo 36mo]

Setup as locked_eval (session_orb 5m/60, 30m range, vwap_aligned, SL/TP 2.0/3.0, spread 0.25, $7/lot,
FEATURES + CONTEXT) except: spread_atr is dropped, and the rolling train window is 24 or 36 months
(1-month test, 24h purge + embargo) over 2020-01-01..2025-12-31. 2026 is not read. Every model trades
p > (1 + c_R) / (1 + b), so calibration matters: a model whose p is too low simply keeps nothing.

  logreg C=1        as locked (StandardScaler + LogisticRegression, C = 1)
  logreg L2-CV      L2 strength chosen per fold by 5-split TimeSeriesSplit inner CV on log loss
  logreg L2-CV+Platt  the same, wrapped in sigmoid calibration (CalibratedClassifierCV, TimeSeriesSplit 5)
  lightgbm          config/research.json lgbm
  catboost d3 / d4  depth 3 / 4, l2_leaf_reg 30, 300 iterations, lr 0.03

Rows are compared on the months both windows test (from the 36-month window's first test month);
24-month rows are also given on their own longer span. Brier skill uses each fold's training base rate.
Stability: sign_stable = share of features whose coefficient sign agrees in >= 80% of folds (logreg),
rank_rho = mean Spearman correlation of feature importance (|coef| or gain) between consecutive folds.
The account is one continuous sim over the span (overall floor off), then the promotion gate's Monte
Carlo. CAUTION: 2025 shaped the setup (Stage A + Stage 1 were researched on it), so 2025 months are
not clean out-of-sample; see the per-year columns. Twelve configurations are compared: multiple testing.
"""
import argparse
import dataclasses
import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backtest import auc, load_m1, profit_factor, simulate_account, windows
from locked_eval import locked_config
from monte_carlo import gate, simulate, trades_per_year
from msle.config import load_risk, load_session
from walk_forward import OUT, _model, build_events, date_range, feature_names, fold_masks, frame, take_mask

START, END = "2020-01-01", "2025-12-31"
ALPHAS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)      # L2 strength = 1 / C, i.e. C from 1 down to 0.001


def logreg_cv():
    kw = dict(cv=TimeSeriesSplit(5), scoring="neg_log_loss", max_iter=2000)
    if "alphas" in inspect.signature(LogisticRegressionCV).parameters:   # scikit-learn >= 1.10
        kw["alphas"] = list(ALPHAS)
    else:
        kw["Cs"] = [1 / a for a in ALPHAS]
    return Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegressionCV(**kw))])


def catboost(depth):
    from catboost import CatBoostClassifier                  # noqa: PLC0415  (experiment-only dependency)
    return CatBoostClassifier(depth=depth, l2_leaf_reg=30, iterations=300, learning_rate=0.03, random_seed=7,
                              verbose=False, thread_count=4, allow_writing_files=False)


MODELS = {
    "logreg C=1": lambda cfg: _model({**cfg, "model": "logreg"}),
    "logreg L2-CV": lambda cfg: logreg_cv(),
    "logreg L2-CV+Platt": lambda cfg: CalibratedClassifierCV(logreg_cv(), method="sigmoid", cv=TimeSeriesSplit(5)),
    "lightgbm": lambda cfg: _model({**cfg, "model": "lightgbm"}),
    "catboost d3": lambda cfg: catboost(3),
    "catboost d4": lambda cfg: catboost(4),
}


def importance(m) -> tuple[np.ndarray, bool, float]:
    """(importance vector, signed?, chosen L2 alpha or nan)."""
    def lr(p):
        est = p.named_steps["logreg"]
        a = getattr(est, "alpha_", None)
        a = 1 / getattr(est, "C_", np.nan) if a is None else a
        return est.coef_[0], float(np.ravel(a)[0]) if np.size(a) else np.nan
    if isinstance(m, Pipeline):
        c, a = lr(m)
        return c, True, a
    if isinstance(m, CalibratedClassifierCV):
        cs = [lr(cc.estimator) for cc in m.calibrated_classifiers_]
        return np.mean([c for c, _ in cs], axis=0), True, float(np.median([a for _, a in cs]))
    if hasattr(m, "booster_"):
        return m.booster_.feature_importance("gain").astype(float), False, np.nan
    return np.asarray(m.get_feature_importance(), dtype=float), False, np.nan


def run_wfo(ev, cfg, make, train):
    names = feature_names(cfg)
    t0, t1 = ev["t0"], ev["t1"]
    n = len(t0)
    prob, fold, base0 = np.full(n, np.nan), np.full(n, -1), np.full(n, np.nan)
    imps, alphas, n_train = [], [], []
    for k, (tr0, te0, te1) in enumerate(windows(int(t0.min()), int(t0.max()), train, cfg["test"])):
        tr, te = fold_masks(t0, t1, tr0, te0, te1, cfg["embargo_h"] * 3600)
        if not te.any() or len(np.unique(ev["y"][tr])) < 2:
            continue
        m = make(cfg).fit(frame(ev["X"][tr], names), ev["y"][tr])
        prob[te] = m.predict_proba(frame(ev["X"][te], names))[:, 1]
        fold[te], base0[te] = k, ev["y"][tr].mean()
        imp, signed, a = importance(m)
        imps.append(imp)
        alphas.append(a)
        n_train.append(int(tr.sum()))
    return prob, fold, base0, np.array(imps), signed, alphas, n_train


def stability(imps, signed) -> dict:
    rho = [spearmanr(np.abs(a), np.abs(b)).statistic for a, b in zip(imps[:-1], imps[1:])]
    out = {"rank_rho": float(np.nanmean(rho))}
    if signed:
        agree = np.maximum((imps > 0).mean(0), (imps < 0).mean(0))
        z = np.abs(imps.mean(0)) / (imps.std(0) + 1e-12)
        out.update(sign_stable=float((agree >= 0.8).mean()), max_z=float(z.max()))
    return out


def account(ev, sel, L, b):
    idx = np.flatnonzero(sel)
    taken, ret = simulate_account(ev["t0"][idx], ev["t1"][idx], ev["day"][idx], ev["r_net"][idx], ev["comm_r"][idx],
                                  np.full(len(idx), np.nan), L, b)
    return idx[taken], np.asarray(ret)


def metrics(ev, cfg, sel, tested, prob, fold, base0, L, b, promo, years) -> dict:
    ti, ret = account(ev, sel, L, b)
    r = ev["r_net"][ti]
    y, p = ev["y"].astype(float), prob
    n = len(r)
    out = {"signals": int(tested.sum()), "trades": n, "ev_r": r.mean() if n else np.nan,
           "t": r.mean() / (r.std(ddof=1) / np.sqrt(n)) if n > 2 else np.nan, "pf": profit_factor(r) if n else np.nan,
           "win": (r > 0).mean() if n else np.nan}
    if np.isfinite(p[tested]).all() and tested.any():
        bs, b0 = ((p[tested] - y[tested]) ** 2).mean(), ((base0[tested] - y[tested]) ** 2).mean()
        out.update(auc=auc(y[tested], p[tested]),
                   auc_fold=np.nanmean([auc(y[tested & (fold == f)], p[tested & (fold == f)])
                                        for f in np.unique(fold[tested])]),
                   brier_skill=1 - bs / b0, p_mean=p[tested].mean(), base=y[tested].mean())
    yr = (ev["t0"][ti].astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970)
    for yy in years:
        out[f"ev_{yy}"] = ev["r_net"][ti][yr == yy].mean() if (yr == yy).any() else np.nan
    if n >= 2:
        mc = simulate(ret, trades_per_year(ev["t0"][ti]), promo["mc_iterations"], promo["block_len"],
                      promo["ruin_pct"], promo["mc_seed"])
        ok, why = gate(mc, promo)
        out.update(total_pct=(np.prod(1 + ret) - 1) * 100, mdd95=mc["mdd95_pct"], ror=mc["ror"],
                   sharpe_p5=mc["sharpe_p5"], gate="PASS" if ok else "fail: " + "; ".join(why))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    ap.add_argument("--windows", nargs="*", default=["24mo", "36mo"])
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*scoring.*")      # LogisticRegressionCV scoring default notice
    cfg = {**locked_config(), "exclude_features": ["spread_atr"], "test": "1mo"}
    promo = cfg["promotion"]
    m1 = date_range(load_m1(args.data), START, END)
    ev = build_events(m1, cfg, load_session())
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    b = cfg["tp_atr"] / cfg["sl_atr"]
    t0 = ev["t0"]
    print(f"{len(t0)} session_orb events {START}..{END}, base rate {ev['y'].mean():.3f}, every signal "
          f"{ev['r_net'].mean():+.3f}R; features {', '.join(feature_names(cfg))}")
    longest = max(args.windows, key=lambda w: int(w[:-2]))
    common = windows(int(t0.min()), int(t0.max()), longest, cfg["test"])[0][1]
    print(f"common test span starts {np.datetime64(common, 's').astype('datetime64[D]')} (first {longest} test month)")
    rows = []
    for w in args.windows:
        for name, make in MODELS.items():
            prob, fold, base0, imps, signed, alphas, n_train = run_wfo(ev, cfg, make, w)
            stab = stability(imps, signed)
            a_med = np.nanmedian(alphas) if np.isfinite(alphas).any() else np.nan
            spans = [("common", t0 >= common)] + ([("own", t0 >= 0)] if w != longest else [])
            for span, inspan in spans:
                tested = (fold >= 0) & inspan
                sel = tested & take_mask(np.nan_to_num(prob, nan=0.0), "breakeven", ev["comm_r"], cfg)
                yrs = sorted({int(str(np.datetime64(int(x), "s"))[:4]) for x in t0[tested]})
                rows.append({"window": w, "model": name, "span": span, "folds": len(n_train),
                             "n_train_med": int(np.median(n_train)), "l2_alpha_med": a_med, **stab,
                             **metrics(ev, cfg, sel, tested, prob, fold, base0, L, b, promo, range(2022, 2026))})
                print(f"  {w} {name:20s} {span:6s} trades {rows[-1]['trades']:4d}  EV {rows[-1]['ev_r']:+.3f}R  "
                      f"t {rows[-1]['t']:.2f}  Brier skill {rows[-1].get('brier_skill', np.nan):+.4f}  "
                      f"AUC {rows[-1].get('auc', np.nan):.3f}", flush=True)
            if w == args.windows[0] and name == "logreg C=1":
                for span, inspan in spans:
                    tested = (fold >= 0) & inspan
                    rows.append({"window": w, "model": "every signal", "span": span, "folds": len(n_train),
                                 **metrics(ev, cfg, tested, tested, np.full(len(t0), np.nan), fold, base0, L, b, promo,
                                           range(2022, 2026))})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "ml_stage2.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    for span in ("common", "own"):
        d = df[df.span == span]
        if len(d):
            print(f"\n== span: {span} ==")
            print(d.drop(columns=["span", "gate"]).to_string(index=False))
            print(d[["window", "model", "gate"]].to_string(index=False))
    print("wrote", OUT / "ml_stage2.csv")


if __name__ == "__main__":
    main()
