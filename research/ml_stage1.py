"""Stage 1 meta-labeling experiment on session_orb (existing dependencies only). Not part of the pipeline.

    python research/ml_stage1.py [--perms 20]

Setup: session_orb 5m/60, 30m range, vwap_aligned, SL/TP 2.0/3.0 ATR, spread 0.25, $7/lot.
Main evaluation: CPCV on 2025 only (N=6 groups, k=2 test groups, 15 splits -> 5 paths; a training
event is purged when its [t0, t1] comes within 24h of a test group's span).
Diagnostic only (touches 2026): monthly walk-forward over 2025-2026, rolling 6mo vs expanding
with a 180-day half-life decay. Running it once (2026-12-24) used up 2026 as a clean holdout for
session_orb + ML. 2020-2024 is the clean test for the config fixed here: logreg, base + context
features, breakeven cutoff.
Trials: 4 models x 2 feature sets x (2 thresholds for classifiers) x 2 weightings = 24 configs, plus
the take-every-signal baseline. DSR uses this trial count and, separately, the ~120 configs looked at
since Stage A (the honest count for this setup's selection).
"""
import argparse
import itertools
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import kurtosis, skew
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import auc, load_config, load_m1, profit_factor, to_bars, windows
from msle.config import load_session
from msle.features import FEATURES, atr
from regime_study import regimes
from stage_a_study import to_cfg
from walk_forward import apply_spread_override, build_events, date_range

SETUP = {"trigger": "session_orb", "setup": ("5m", 60), "orb_minutes": 30, "trend_filter": "vwap_aligned",
         "sltp": (2.0, 3.0)}
CONTEXT = ("d_prev_h", "d_prev_l", "d_prev_c", "atr5m_atr1h", "atr5d_atr20d")
EMB = 24 * 3600
ND = NormalDist()


# ---- data ----------------------------------------------------------------------------------
def events(m1, session):
    cfg = {**to_cfg(SETUP, 0.25), "exclude_features": []}             # the feature set this study ran with
    m1 = apply_spread_override(m1, cfg["spread_override"])     # regimes() / 1h bars read mid prices too
    ev = build_events(m1, cfg, session)
    a5 = ev["sl_d"] / cfg["sl_atr"]                                   # 5M ATR at the signal bar
    reg, _ = regimes(m1)
    ix = np.searchsorted(reg["day"], ev["day"])
    assert (reg["day"][ix] == ev["day"]).all()
    h1 = to_bars(m1, 60)
    a1 = atr(h1["h"], h1["l"], h1["c"], 14)
    j = np.searchsorted(h1["ts"] + 3600, ev["t0"], side="right") - 1  # last 1h bar closed by t0
    px = ev["entry"]
    ctx = np.column_stack([(px - reg["prev_h"][ix]) / a5, (px - reg["prev_l"][ix]) / a5, (px - reg["prev_c"][ix]) / a5,
                           a5 / a1[j], reg["vol_ratio"][ix]])
    ev["Xc"] = np.column_stack([ev["X"], ctx]).astype(np.float64)
    ok = np.isfinite(ev["Xc"]).all(axis=1)              # first ~20 trading days: no ATR(20d) history yet
    ev = {k: v[ok] for k, v in ev.items()}               # same events for every feature set
    ev["uniq"] = uniqueness(ev["t0"], ev["t1"])
    ev["b"] = cfg["tp_atr"] / cfg["sl_atr"]
    return ev, cfg


def uniqueness(t0, t1):
    """Average 1/concurrency over each label's minutes (Lopez de Prado's sample uniqueness)."""
    u = np.ones(len(t0))
    for i in range(len(t0)):
        m = np.arange(t0[i], t1[i], 60)
        if not len(m):
            continue
        c = ((t0[None, :] <= m[:, None]) & (t1[None, :] > m[:, None])).sum(1)
        u[i] = (1.0 / np.maximum(c, 1)).mean()
    return u


# ---- models --------------------------------------------------------------------------------
def make(name, cfg):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    if name == "lightgbm":
        return LGBMClassifier(**cfg["lgbm"])
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "huber":
        return make_pipeline(StandardScaler(), HuberRegressor(alpha=1e-2, max_iter=1000))
    raise ValueError(name)


CLASSIFIERS, REGRESSORS = ("logreg", "lightgbm"), ("ridge", "huber")


def fit(name, cfg, X, y, r, w):
    m = make(name, cfg)
    target = y if name in CLASSIFIERS else r
    if len(np.unique(y)) < 2:
        return None
    kw = {} if w is None else ({"sample_weight": w} if name == "lightgbm" else
                               {f"{m.steps[-1][0]}__sample_weight": w})
    return m.fit(pd.DataFrame(X), target, **kw)


def score(name, m, X):
    return m.predict_proba(pd.DataFrame(X))[:, 1] if name in CLASSIFIERS else m.predict(pd.DataFrame(X))


def take(name, s, comm_r, b, th):
    if name in REGRESSORS:
        return s > 0                                       # predicted net R > 0
    return s > (1 + comm_r) / (1 + b) if th == "breakeven" else s >= th


def grid_threshold(name, cfg, X, y, r, t0, t1, w, comm_r, b):
    """The pipeline's inner-validation p grid (last 20% of training, purged), fallback 0.5."""
    order = np.argsort(t0)
    split = t0[order[int(len(order) * (1 - cfg["val_frac"]))]]
    fi, va = t1 < split - EMB, t0 >= split
    m = fit(name, cfg, X[fi], y[fi], r[fi], None if w is None else w[fi])
    if m is None:
        return 0.5
    p = score(name, m, X[va])
    lo, hi, step = cfg["p_grid"]
    best, th = -np.inf, 0.5
    for c in np.arange(lo, hi + 1e-9, step):
        k = p >= c
        if k.sum() >= cfg["min_val_trades"] and r[va][k].mean() > best:
            best, th = r[va][k].mean(), float(c)
    return th


# ---- CPCV ----------------------------------------------------------------------------------
def cpcv_splits(t0, t1, n_groups=6, k=2):
    order = np.argsort(t0, kind="stable")
    groups = np.array_split(order, n_groups)
    combos = list(itertools.combinations(range(n_groups), k))
    out = []
    for c in combos:
        test = np.concatenate([groups[g] for g in c])
        train = np.ones(len(t0), dtype=bool)
        train[test] = False
        for g in c:
            lo, hi = t0[groups[g]].min() - EMB, t1[groups[g]].max() + EMB
            train &= ~((t1 >= lo) & (t0 <= hi))           # purge + embargo on both sides
        out.append((np.flatnonzero(train), c))
    # paths: for group g, the j-th combo containing g supplies path j's predictions for g
    paths = [[(g, [ci for ci, c in enumerate(combos) if g in c][j]) for g in range(n_groups)]
             for j in range(math.comb(n_groups - 1, k - 1))]
    return groups, out, paths


def metrics(y, r, s, sel, is_clf, base_p):
    rt = r[sel]
    out = {"n": int(sel.sum()), "ev": float(rt.mean()) if sel.any() else np.nan,
           "pf": profit_factor(rt) if sel.any() else np.nan,
           "sr": float(rt.mean() / rt.std()) if sel.sum() > 1 and rt.std() > 0 else np.nan,
           "auc": auc(y, s), "brier": float(((s - y) ** 2).mean()) if is_clf else np.nan,
           "brier0": float(((base_p - y) ** 2).mean())}
    return out, rt


def run_cpcv(ev, cfg, name, feats, th_mode, weight, rng=None):
    X = ev["Xc"] if feats == "base+ctx" else ev["X"].astype(np.float64)
    y, r = ev["y"].astype(int), ev["r_net"]
    groups, splits, paths = cpcv_splits(ev["t0"], ev["t1"])
    pred, base, sel = {}, {}, {}
    for ci, (tr, combo) in enumerate(splits):
        yt, rt = y[tr], r[tr]
        if rng is not None:                                  # randomized-label test: shuffle within the fold
            p = rng.permutation(len(tr))
            yt, rt = yt[p], rt[p]
        w = ev["uniq"][tr] if weight == "uniq" else None
        m = fit(name, cfg, X[tr], yt, rt, w)
        test = np.concatenate([groups[g] for g in combo])
        s = score(name, m, X[test]) if m is not None else np.full(len(test), 0.5)
        th = (grid_threshold(name, cfg, X[tr], yt, rt, ev["t0"][tr], ev["t1"][tr], w, ev["comm_r"][tr], ev["b"])
              if th_mode == "grid" and name in CLASSIFIERS else th_mode)
        k = take(name, s, ev["comm_r"][test], ev["b"], th)
        for g in combo:
            mask = np.isin(test, groups[g])
            pred[ci, g], sel[ci, g], base[ci, g] = s[mask], k[mask], yt.mean()
    res, rets = [], []
    for path in paths:
        idx = np.concatenate([groups[g] for g, _ in path])
        s = np.concatenate([pred[ci, g] for g, ci in path])
        k = np.concatenate([sel[ci, g] for g, ci in path])
        b0 = np.concatenate([np.full(len(groups[g]), base[ci, g]) for g, ci in path])
        m, rt = metrics(y[idx], r[idx], s, k, name in CLASSIFIERS, b0)
        m["auc_g"] = float(np.nanmean([auc(y[groups[g]], pred[ci, g]) for g, ci in path]))   # no cross-fold pooling
        res.append(m)
        rets.append(rt)
    return res, rets


def summarize_paths(res):
    a = {k: np.array([p[k] for p in res], dtype=float) for k in res[0]}
    return {"n_med": np.nanmedian(a["n"]), "ev_med": np.nanmedian(a["ev"]), "ev_min": np.nanmin(a["ev"]),
            "ev_max": np.nanmax(a["ev"]), "pf_med": np.nanmedian(a["pf"]), "sr_med": np.nanmedian(a["sr"]),
            "auc_med": np.nanmedian(a["auc_g"]), "auc_min": np.nanmin(a["auc_g"]), "auc_pooled": np.nanmedian(a["auc"]),
            "brier_med": np.nanmedian(a["brier"]), "brier_skill": 1 - np.nanmedian(a["brier"]) / np.nanmedian(a["brier0"]),
            "paths_pos": int((a["ev"] > 0).sum())}


def dsr(sr, n_trials, sr_var, T, g3, g4):
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), per-trade Sharpe; g4 = raw kurtosis."""
    if not np.isfinite(sr) or T < 3:
        return np.nan
    e = 0.5772156649
    sr0 = math.sqrt(sr_var) * ((1 - e) * ND.inv_cdf(1 - 1 / n_trials) + e * ND.inv_cdf(1 - 1 / (n_trials * math.e)))
    z = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    return ND.cdf(z)


# ---- walk-forward diagnostic ------------------------------------------------------------------
def run_wfo(ev, cfg, name, mode):
    X, y, r, t0, t1 = ev["Xc"], ev["y"].astype(int), ev["r_net"], ev["t0"], ev["t1"]
    first = int(t0.min())
    sel = np.zeros(len(t0), dtype=bool)
    tested = np.zeros(len(t0), dtype=bool)
    for tr0, te0, te1 in windows(first, int(t0.max()), "6mo", "1mo"):
        lo = tr0 if mode == "rolling" else first
        tr = (t0 >= lo) & (t1 < te0 - EMB)
        te = (t0 >= te0) & (t0 < te1)
        if not te.any():
            continue
        w = 0.5 ** ((te0 - t0[tr]) / (180 * 86400)) if mode == "expanding_decay" else None
        m = fit(name, cfg, X[tr], y[tr], r[tr], w)
        if m is None:
            continue
        sel[te] = take(name, score(name, m, X[te]), ev["comm_r"][te], ev["b"], "breakeven")
        tested |= te
    return sel, tested


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perms", type=int, default=20)
    args = ap.parse_args()
    session, cfg = load_session(), load_config()
    m1_all = load_m1()
    ev, _ = events(date_range(m1_all, "2025-01-01", "2025-12-31"), session)
    print(f"2025 events: {len(ev['t0'])}, base rate {ev['y'].mean():.3f}, mean r_net {ev['r_net'].mean():+.3f}, "
          f"uniqueness min/mean {ev['uniq'].min():.3f}/{ev['uniq'].mean():.3f}, "
          f"breakeven p ~ {np.mean((1 + ev['comm_r']) / (1 + ev['b'])):.3f}")

    rows, all_rets = [], {}
    configs = [(m, f, t, w) for m in CLASSIFIERS for f in ("base", "base+ctx") for t in ("breakeven", "grid")
               for w in ("none", "uniq")]
    configs += [(m, f, "E[R]>0", w) for m in REGRESSORS for f in ("base", "base+ctx") for w in ("none", "uniq")]
    for c in configs:
        res, rets = run_cpcv(ev, cfg, *c)
        rows.append({"model": c[0], "features": c[1], "threshold": c[2], "weights": c[3], **summarize_paths(res)})
        all_rets[c] = np.concatenate(rets)
    # take-every-signal baseline: identical on every path
    r = ev["r_net"]
    rows.append({"model": "every signal", "features": "-", "threshold": "-", "weights": "-", "n_med": len(r),
                 "ev_med": r.mean(), "ev_min": r.mean(), "ev_max": r.mean(), "pf_med": profit_factor(r),
                 "sr_med": r.mean() / r.std(), "auc_med": np.nan, "auc_min": np.nan, "auc_pooled": np.nan, "brier_med": np.nan,
                 "brier_skill": np.nan, "paths_pos": 5 if r.mean() > 0 else 0})
    all_rets["every"] = r
    df = pd.DataFrame(rows)
    sr_var = np.nanvar(df["sr_med"])
    for n_trials, col in ((len(df), "dsr_here"), (len(df) + 96, "dsr_all")):
        df[col] = [dsr(row.sr_med, n_trials, sr_var, row.n_med, float(skew(rt)) if len(rt) > 2 else 0,
                       float(kurtosis(rt, fisher=False)) if len(rt) > 3 else 3)
                   for row, rt in zip(df.itertuples(), all_rets.values())]
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format)
    print("\nCPCV on 2025 (5 paths; ev in net R/trade; auc = mean within-group AUC; brier_skill > 0 beats the "
          "training base rate; uniqueness weights are all 1.0 here, so 'uniq' rows duplicate 'none')")
    df = df[df.weights != "uniq"]
    print(df.sort_values("ev_med", ascending=False).to_string(index=False))

    rng = np.random.default_rng(7)
    print(f"\nrandomized-label test ({args.perms} shuffles of y_train / r_train inside every CPCV fold):")
    for c in (("logreg", "base+ctx", "breakeven", "none"), ("lightgbm", "base+ctx", "breakeven", "none"),
              ("ridge", "base+ctx", "E[R]>0", "none")):
        s = [summarize_paths(run_cpcv(ev, cfg, *c, rng=rng)[0]) for _ in range(args.perms)]
        a, e = np.array([x["auc_med"] for x in s]), np.array([x["ev_med"] for x in s])
        real = df[(df.model == c[0]) & (df.features == c[1]) & (df.threshold == c[2]) & (df.weights == c[3])].iloc[0]
        print(f"  {c[0]:8s} {c[1]}: shuffled AUC {a.mean():.3f} ± {a.std():.3f}, EV {np.nanmean(e):+.3f} ± {np.nanstd(e):.3f}"
              f" | real AUC {real.auc_med:.3f}, EV {real.ev_med:+.3f} | real AUC percentile {(a < real.auc_med).mean():.2f}")

    print("\n*** DIAGNOSTIC ONLY: walk-forward over 2025-2026 (2026 is the sealed holdout; read, do not tune) ***")
    ev2, _ = events(date_range(m1_all, "2025-01-01", None), session)
    cut = int(pd.Timestamp("2026-01-01", tz="UTC").timestamp())
    for name, mode in itertools.product(("logreg", "lightgbm", "ridge"), ("rolling", "expanding_decay")):
        sel, tested = run_wfo(ev2, cfg, name, mode)
        parts = []
        for lab, per in (("2025H2", tested & (ev2["t0"] < cut)), ("2026", tested & (ev2["t0"] >= cut))):
            k, rr = sel & per, ev2["r_net"]
            parts.append(f"{lab}: model {k.sum():3d} @ {rr[k].mean() if k.any() else float('nan'):+.3f} "
                         f"PF {profit_factor(rr[k]) if k.any() else float('nan'):.2f} | every {per.sum():3d} @ {rr[per].mean():+.3f}")
        print(f"  {name:8s} {mode:15s} " + "   ".join(parts))


if __name__ == "__main__":
    main()
