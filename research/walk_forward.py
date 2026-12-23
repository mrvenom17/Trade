"""Purged, embargoed walk-forward of the LightGBM meta-labeler over displacement signals.

    python research/walk_forward.py [--data research/data/xauusd_m1_2025.parquet ...]

Per fold: train on `train` (6 months), test on the next `test` (1 month), roll by `test`.
Training events are purged when their label window [t0, t1] reaches into the
embargo + test period (t1 >= test_start - embargo). The probability threshold is chosen on the last
`val_frac` of the training events (purged the same way) by mean net R per trade, with at least
`min_val_trades` trades. Then the model is refit on the whole purged training set.
Writes research/out/wfo_trades.parquet and research/out/wfo_summary.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier

from backtest import ROOT, auc, load_config, load_m1, m1_arrays, simulate_account, summarize, to_bars, windows
from msle.config import load_risk, load_session
from msle.features import FEATURES, bar_features, trading_day_ids, vectors
from msle.strategies.displacement import sides, tradable
from triple_barrier import NO_DATA, label

OUT = ROOT / "research" / "out"


def build_events(m1: pl.DataFrame, cfg: dict, session) -> dict:
    """One row per tradable displacement signal: features at the signal bar plus its label."""
    tf = cfg["timeframe_min"]
    bars = to_bars(m1, tf)
    f = bar_features(bars, tf, cfg["atr_period"], cfg["displacement_k"])
    close_ts = bars["ts"] + tf * 60
    side = sides(bars["o"], bars["c"], f["atr"], cfg["displacement_k"])
    cand = np.flatnonzero(side)
    X = vectors(f, cand, side[cand])
    ok = np.isfinite(X).all(axis=1)
    cand, X = cand[ok], X[ok]
    keep = tradable(close_ts[cand], session)
    cand, X = cand[keep], X[keep]
    lab = label(close_ts[cand], side[cand], f["atr"][cand], m1_arrays(m1, cfg["spread_floor"]), cfg, session)
    good = lab["reason"] != NO_DATA
    ev = {"t0": close_ts[cand][good], "side": side[cand][good].astype(np.int8), "X": X[good],
          **{k: v[good] for k, v in lab.items()}}
    ev["day"] = trading_day_ids(ev["t0"])
    return ev


def _model(cfg):
    return LGBMClassifier(**cfg["lgbm"])


def fit_with_threshold(X, y, r, t0, t1, cfg) -> tuple[LGBMClassifier | None, float, dict]:
    """Fit on the purged early part, choose p on the late part, refit on everything."""
    emb = cfg["embargo_h"] * 3600
    order = np.argsort(t0, kind="stable")
    split = t0[order[int(len(order) * (1 - cfg["val_frac"]))]] if len(order) else 0
    fit = t1 < split - emb
    val = t0 >= split
    info = {"n_train": int(len(y)), "n_fit": int(fit.sum()), "n_val": int(val.sum())}
    if len(np.unique(y[fit])) < 2 or len(np.unique(y)) < 2:
        return None, 0.5, {**info, "skipped": "one class only"}
    p = _model(cfg).fit(X[fit], y[fit]).predict_proba(X[val])[:, 1]
    lo, hi, step = cfg["p_grid"]
    best, th = -np.inf, None
    for c in np.arange(lo, hi + 1e-9, step):
        take = p >= c
        if take.sum() >= cfg["min_val_trades"] and r[val][take].mean() > best:
            best, th = r[val][take].mean(), float(round(c, 4))
    info.update(val_auc=auc(y[val], p), val_ev_r=None if th is None else float(best))
    if th is None:
        th, info["threshold_fallback"] = 0.5, True
    return _model(cfg).fit(X, y), th, info


def fold_masks(t0, t1, tr0: int, te0: int, te1: int, embargo_s: int):
    """Train: starts in [tr0, te0) and its label window ends before te0 - embargo (purge + embargo).
    Test: starts in [te0, te1)."""
    return (t0 >= tr0) & (t1 < te0 - embargo_s), (t0 >= te0) & (t0 < te1)


def walk_forward(ev: dict, cfg: dict) -> tuple[pl.DataFrame, list[dict]]:
    emb = cfg["embargo_h"] * 3600
    t0, t1 = ev["t0"], ev["t1"]
    rows, folds = [], []
    for k, (tr0, te0, te1) in enumerate(windows(int(t0.min()), int(t0.max()), cfg["train"], cfg["test"])):
        train, test = fold_masks(t0, t1, tr0, te0, te1, emb)
        model, th, info = fit_with_threshold(ev["X"][train], ev["y"][train], ev["r_net"][train],
                                             t0[train], t1[train], cfg)
        info.update(fold=k, train_start=tr0, test_start=te0, test_end=te1, n_test=int(test.sum()), threshold=th)
        if model is None or not test.any():
            folds.append(info)
            continue
        p = model.predict_proba(ev["X"][test])[:, 1]
        idx = np.flatnonzero(test)
        info.update(test_auc=auc(ev["y"][idx], p), taken=int((p >= th).sum()))
        folds.append(info)
        rows.append(pl.DataFrame({"i": idx, "fold": k, "prob": p, "take": p >= th}))
    return (pl.concat(rows) if rows else pl.DataFrame(schema={"i": pl.Int64, "fold": pl.Int64,
                                                                "prob": pl.Float64, "take": pl.Boolean})), folds


def evaluate(ev: dict, oos: pl.DataFrame, cfg: dict, L) -> dict:
    """Account sims of the out-of-sample trades: meta-filtered (with Kelly) and primary-only."""
    b = cfg["tp_atr"] / cfg["sl_atr"]
    out = {}
    for name, sel, use_prob in (("meta", oos.filter("take"), True), ("primary", oos, False)):
        i = sel["i"].to_numpy()
        prob = sel["prob"].to_numpy() if use_prob else np.full(len(i), np.nan)
        taken, ret = simulate_account(ev["t0"][i], ev["t1"][i], ev["day"][i], ev["r_net"][i], ev["comm_r"][i],
                                      prob, L, b)
        out[name] = {**summarize(ev["r_net"][i][taken], ret, ev["day"][i][taken]),
                     "signals": int(len(i)), "_ret": ret, "_t0": ev["t0"][i][taken]}
    return out


def run(paths=None, cfg=None):
    cfg = cfg or load_config()
    session, L = load_session(), load_risk()
    m1 = load_m1(paths)
    ev = build_events(m1, cfg, session)
    oos, folds = walk_forward(ev, cfg)
    return ev, oos, folds, evaluate(ev, oos, cfg, L), cfg


def _public(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    args = ap.parse_args()
    ev, oos, folds, res, cfg = run(args.data)
    OUT.mkdir(parents=True, exist_ok=True)
    oos.with_columns(t0=pl.Series(ev["t0"][oos["i"].to_numpy()]), r_net=pl.Series(ev["r_net"][oos["i"].to_numpy()]),
                     y=pl.Series(ev["y"][oos["i"].to_numpy()])).write_parquet(OUT / "wfo_trades.parquet")
    summary = {"events": int(len(ev["t0"])), "base_rate": float(ev["y"].mean()) if len(ev["y"]) else None,
               "features": list(FEATURES), "folds": folds, **{k: _public(v) for k, v in res.items()}}
    (OUT / "wfo_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"{summary['events']} signals, TP-first base rate {summary['base_rate']:.3f}, {len(folds)} folds")
    for f in folds:
        print(f"  fold {f['fold']:2d}: train {f['n_train']:4d} test {f['n_test']:3d} p>={f['threshold']:.2f} "
              f"taken {f.get('taken', 0):3d} test AUC {f.get('test_auc', float('nan')):.3f}")
    for k in ("primary", "meta"):
        s = _public(res[k])
        print(f"  {k:7s}: " + ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in s.items()))


if __name__ == "__main__":
    main()
