"""Purged, embargoed walk-forward of the LightGBM meta-labeler over Stage A signals.

    python research/walk_forward.py [--data research/data/xauusd_m1_2025.parquet ...]
        [--trigger displacement|displacement_pullback|vwap_fade] [--timeframe 5m|15m] [--spread-override 0.25]

Trigger, timeframe, spread, model (lightgbm | logreg), threshold (grid | breakeven) and the causal
context features default to config/research.json.
threshold "grid": p chosen on the inner validation slice (below). "breakeven": take a trade when
p > (1 + c_R) / (1 + b), its own break-even probability (c_R = commission in R, b = TP/SL); no tuning. --spread-override replaces the
Dukascopy spread with a constant (ask = bid + value on every M1 bar, features included) to separate
signal edge from spread drag.

Per fold: train on `train` (6 months), test on the next `test` (1 month), roll by `test`.
Training events are purged when their label window [t0, t1] reaches into the
embargo + test period (t1 >= test_start - embargo). The probability threshold is chosen on the last
`val_frac` of the training events (purged the same way) by mean net R per trade, with at least
`min_val_trades` trades. Then the model is refit on the whole purged training set.
Writes research/out/wfo_trades.parquet and research/out/wfo_summary.json.
"""
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backtest import ROOT, auc, load_config, load_m1, m1_arrays, simulate_account, summarize, to_bars, windows
from msle.config import load_risk, load_session
from msle.features import FEATURES, FEATURES_CTX, bar_features, trading_day_ids, vectors
from msle.strategies.displacement import (TRIGGERS, asian_sweep_sides, fade_sides, first_per_key, orb_sides,
                                          pullback_price, sides, tradable)
from triple_barrier import NO_DATA, label

OUT = ROOT / "research" / "out"


def tf_minutes(cfg: dict) -> int:
    tf = cfg["timeframe"]
    if tf not in ("5m", "15m"):
        raise ValueError(f"timeframe must be '5m' or '15m', not {tf!r}")
    return int(tf[:-1])


def apply_spread_override(m1: pl.DataFrame, spread: float | None) -> pl.DataFrame:
    """Constant spread: ask = bid + spread on every bar. Without one, bid-only bars (null ask, from
    dukascopy_ingest.py --bid-only) are refused: their spread is unknown, not zero."""
    if spread is None:
        if m1["ask_c"].null_count():
            raise ValueError(f"{m1['ask_c'].null_count():,} bid-only M1 bars (no ask): pass --spread-override")
        return m1
    return m1.with_columns(spread=pl.lit(float(spread)), **{f"ask_{x}": pl.col(f"bid_{x}") + spread for x in "ohlc"})


def build_events(m1: pl.DataFrame, cfg: dict, session) -> dict:
    """One row per tradable Stage A signal: features at the signal bar plus its label."""
    tf, trig, k = tf_minutes(cfg), cfg["trigger"], cfg["displacement_k"]
    if trig not in TRIGGERS:
        raise ValueError(f"trigger must be one of {TRIGGERS}, not {trig!r}")
    m1 = apply_spread_override(m1, cfg.get("spread_override"))
    bars = to_bars(m1, tf)
    f = bar_features(bars, tf, cfg["atr_period"], k, context=cfg.get("context_features", False))
    close_ts = bars["ts"] + tf * 60
    key = None
    if trig == "vwap_fade":
        side = fade_sides(bars["o"], bars["c"], f["atr"], f["vwap_z"], k, cfg["vwap_z_min"])
    elif trig == "asian_sweep":
        a, b = (int(x[:2]) * 60 + int(x[3:]) for x in cfg["asian_range_utc"])
        if a != 0:
            raise ValueError("asian_range_utc must start at 00:00 (ranges are per UTC day)")
        side, key = asian_sweep_sides(bars["ts"], bars["h"], bars["l"], bars["c"], tf, b)
    elif trig == "session_orb":
        side, key = orb_sides(bars["ts"], bars["h"], bars["l"], bars["c"], tf, session, cfg["orb_minutes"])
    else:
        side = sides(bars["o"], bars["c"], f["atr"], k)
    cand = np.flatnonzero(side)
    cand = cand[tradable(close_ts[cand], session)]
    if key is not None:                                   # one signal per range, decided before any filter
        cand = first_per_key(cand, key)
    flt = cfg.get("trend_filter", "none")
    if flt == "vwap_aligned":                             # long only above session VWAP, short only below
        cand = cand[np.sign(f["vwap_z"][cand]) == side[cand]]
    elif flt != "none":
        raise ValueError(f"trend_filter must be 'none' or 'vwap_aligned', not {flt!r}")
    X = vectors(f, cand, side[cand], feature_names(cfg))
    ok = np.isfinite(X).all(axis=1)
    cand, X = cand[ok], X[ok]
    limit = pullback_price(bars["o"][cand], bars["c"][cand], cfg["pullback_frac"]) \
        if trig == "displacement_pullback" else None
    floor = cfg["spread_floor"] if cfg.get("spread_override") is None else 0.0
    lab = label(close_ts[cand], side[cand], f["atr"][cand], m1_arrays(m1, floor), cfg, session, limit)
    good = lab["reason"] != NO_DATA                       # also drops unfilled pullback limits
    ev = {"t0": lab.pop("t_in")[good], "side": side[cand][good].astype(np.int8), "X": X[good],
          **{key: v[good] for key, v in lab.items()}}
    ev["day"] = trading_day_ids(ev["t0"])
    if "trend_eff" in f:                                  # context on: kept for rule-based regime filters
        ev["trend_eff"] = f["trend_eff"][cand][good]
    return ev


MODELS = ("lightgbm", "logreg")
THRESHOLDS = ("grid", "breakeven")


def feature_names(cfg: dict) -> tuple[str, ...]:
    """Model inputs: FEATURES (+ CONTEXT), minus cfg["exclude_features"]. spread_atr is excluded by
    default: on bid-only history with a constant spread it is just spread / ATR, and live spreads
    differ. Spread is enforced by the gatekeeper's spread gate instead."""
    names = FEATURES_CTX if cfg.get("context_features", False) else FEATURES
    drop = set(cfg.get("exclude_features", ()))
    if "side" in drop or drop - set(names):
        raise ValueError(f"exclude_features {sorted(drop)}: 'side' is required; others must be in {names}")
    return tuple(n for n in names if n not in drop)


def _model(cfg):
    name = cfg.get("model", "lightgbm")
    if name == "logreg":                          # scaler is fit inside each training fit only
        kw = dict(cfg["logreg"])
        if "alpha" in inspect.signature(LogisticRegression).parameters:     # scikit-learn >= 1.10: alpha = 1 / C
            kw["alpha"] = 1.0 / kw.pop("C")
        return Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(**kw))])
    if name != "lightgbm":
        raise ValueError(f"model must be one of {MODELS}, not {name!r}")
    return LGBMClassifier(**cfg["lgbm"])


def breakeven_p(comm_r, b: float) -> np.ndarray:
    """Probability of TP-first at which a trade's expected net R is 0: p·b - (1 - p) - c_R = 0."""
    return (1 + np.asarray(comm_r, dtype=np.float64)) / (1 + b)


def take_mask(p, th, comm_r, cfg) -> np.ndarray:
    """th: a probability (grid) or "breakeven"."""
    if th == "breakeven":
        return np.asarray(p) > breakeven_p(comm_r, cfg["tp_atr"] / cfg["sl_atr"])
    return np.asarray(p) >= th


def frame(X, names=None) -> pd.DataFrame:
    """Model input with feature names, for fit and predict alike (sklearn warns on a mismatch)."""
    X = np.asarray(X, dtype=np.float32)
    return pd.DataFrame(X, columns=list(names if names is not None else FEATURES_CTX[: X.shape[1]]))


def proba(model, X) -> np.ndarray:
    return model.predict_proba(frame(X, getattr(model, "feature_names_in_", None)))[:, 1]


def fit_with_threshold(X, y, r, t0, t1, cfg) -> tuple[object | None, float | str, dict]:
    """grid: fit on the purged early part, choose p on the late part, refit on everything.
    breakeven: fit on everything; the threshold is each trade's break-even probability."""
    if cfg.get("threshold", "grid") == "breakeven":
        if len(np.unique(y)) < 2:
            return None, "breakeven", {"n_train": int(len(y)), "skipped": "one class only"}
        return _model(cfg).fit(frame(X, feature_names(cfg)), y), "breakeven", {"n_train": int(len(y))}
    if cfg.get("threshold", "grid") != "grid":
        raise ValueError(f"threshold must be one of {THRESHOLDS}, not {cfg['threshold']!r}")
    emb = cfg["embargo_h"] * 3600
    order = np.argsort(t0, kind="stable")
    split = t0[order[int(len(order) * (1 - cfg["val_frac"]))]] if len(order) else 0
    fit = t1 < split - emb
    val = t0 >= split
    info = {"n_train": int(len(y)), "n_fit": int(fit.sum()), "n_val": int(val.sum())}
    if len(np.unique(y[fit])) < 2 or len(np.unique(y)) < 2:
        return None, 0.5, {**info, "skipped": "one class only"}
    p = proba(_model(cfg).fit(frame(X[fit], feature_names(cfg)), y[fit]), X[val])
    lo, hi, step = cfg["p_grid"]
    best, th = -np.inf, None
    for c in np.arange(lo, hi + 1e-9, step):
        take = p >= c
        if take.sum() >= cfg["min_val_trades"] and r[val][take].mean() > best:
            best, th = r[val][take].mean(), float(round(c, 4))
    info.update(val_auc=auc(y[val], p), val_ev_r=None if th is None else float(best))
    if th is None:
        th, info["threshold_fallback"] = 0.5, True
    return _model(cfg).fit(frame(X, feature_names(cfg)), y), th, info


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
        p = proba(model, ev["X"][test])
        idx = np.flatnonzero(test)
        take = take_mask(p, th, ev["comm_r"][idx], cfg)
        info.update(test_auc=auc(ev["y"][idx], p), taken=int(take.sum()))
        folds.append(info)
        rows.append(pl.DataFrame({"i": idx, "fold": k, "prob": p, "take": take}))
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


def date_range(m1: pl.DataFrame, start: str | None = None, end: str | None = None) -> pl.DataFrame:
    """Keep M1 bars from `start` 00:00 UTC through `end` 23:59 UTC (ISO dates, either may be None)."""
    from datetime import date
    if start:
        m1 = m1.filter(pl.col("ts").dt.date() >= date.fromisoformat(start))
    if end:
        m1 = m1.filter(pl.col("ts").dt.date() <= date.fromisoformat(end))
    return m1


def run(paths=None, cfg=None):
    cfg = cfg or load_config()
    session, L = load_session(), load_risk()
    m1 = date_range(load_m1(paths), cfg.get("from"), cfg.get("to"))
    ev = build_events(m1, cfg, session)
    oos, folds = walk_forward(ev, cfg)
    return ev, oos, folds, evaluate(ev, oos, cfg, L), cfg


def _public(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def cli(doc: str, extra=None):
    """Shared CLI of walk_forward / monte_carlo / export_onnx: returns (args, config with overrides)."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    ap.add_argument("--trigger", choices=TRIGGERS)
    ap.add_argument("--timeframe", choices=("5m", "15m"))
    ap.add_argument("--spread-override", type=float, help="constant spread in price units, e.g. 0.25")
    ap.add_argument("--trend-filter", choices=("none", "vwap_aligned"))
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--threshold", choices=THRESHOLDS)
    ap.add_argument("--context", dest="context_features", action=argparse.BooleanOptionalAction, default=None,
                    help="add the causal context features (prior-day levels, ATR ratios)")
    ap.add_argument("--from", dest="from_", metavar="YYYY-MM-DD", help="first M1 date used (UTC)")
    ap.add_argument("--to", metavar="YYYY-MM-DD", help="last M1 date used (UTC), e.g. 2025-12-31 to hold out 2026")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=JSON",
                    help="override any config/research.json key, e.g. --set sl_atr=2.0 --set trend_filter='\"vwap_aligned\"'")
    if extra:
        extra(ap)
    args = ap.parse_args()
    cfg = load_config()
    for kv in args.overrides:
        key, _, val = kv.partition("=")
        if key not in cfg:
            ap.error(f"--set {key}: not a config/research.json key")
        try:
            cfg[key] = json.loads(val)
        except json.JSONDecodeError:
            cfg[key] = val                                # bare strings: --set trend_filter=vwap_aligned
    for key in ("trigger", "timeframe", "spread_override", "trend_filter", "to", "model", "threshold",
                "context_features"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.from_:
        cfg["from"] = args.from_
    return args, cfg


def setup(cfg: dict) -> dict:
    return {"trigger": cfg["trigger"], "timeframe": cfg["timeframe"], "spread_override": cfg.get("spread_override"),
            "trend_filter": cfg.get("trend_filter", "none"), "from": cfg.get("from"), "to": cfg.get("to"),
            "model": cfg.get("model", "lightgbm"), "threshold": cfg.get("threshold", "grid"),
            "context_features": cfg.get("context_features", False)}


def main():
    args, cfg = cli(__doc__)
    ev, oos, folds, res, cfg = run(args.data, cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    oos.with_columns(t0=pl.Series(ev["t0"][oos["i"].to_numpy()]), r_net=pl.Series(ev["r_net"][oos["i"].to_numpy()]),
                     y=pl.Series(ev["y"][oos["i"].to_numpy()])).write_parquet(OUT / "wfo_trades.parquet")
    summary = {**setup(cfg), "events": int(len(ev["t0"])), "base_rate": float(ev["y"].mean()) if len(ev["y"]) else None,
               "features": list(feature_names(cfg)), "folds": folds, **{k: _public(v) for k, v in res.items()}}
    (OUT / "wfo_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"{setup(cfg)}: {summary['events']} signals, TP-first base rate {summary['base_rate']:.3f}, {len(folds)} folds")
    for f in folds:
        th = f["threshold"] if isinstance(f["threshold"], str) else f"p>={f['threshold']:.2f}"
        print(f"  fold {f['fold']:2d}: train {f['n_train']:4d} test {f['n_test']:3d} {th} "
              f"taken {f.get('taken', 0):3d} test AUC {f.get('test_auc', float('nan')):.3f}")
    for k in ("primary", "meta"):
        s = _public(res[k])
        print(f"  {k:7s}: " + ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in s.items()))


if __name__ == "__main__":
    main()
