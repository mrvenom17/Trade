"""Shadow meta-labeler lab (read-only research; never changes Model 0). See msle/shadow_meta.py for the features.

    PYTHONPATH=python:research python research/meta_label_lab.py            # walk-forward report only
    PYTHONPATH=python:research python research/meta_label_lab.py --freeze   # + fit and freeze models/shadow_meta_v1.*

Events: the 2020-2024 research exports and the 2025-2026 holdout exports of #1 #2 #4 #7 and Gotobi, with net R
(real / modelled costs, as exported) and label = net R > 0. Archetypes: momentum_trend (#1 #2 #7, pooled, strategy
one-hot), mean_reversion (#4 alone, low sample), calendar_flow (Gotobi: features logged, never scored).
Validation: expanding walk-forward, test = each calendar year 2022-2026. Inside each training set a chronological
fit / validation / calibration split (70 / 15 / 15); every boundary (train | val | cal | test) is purged of
events whose [event_start, event_end] reaches within EMBARGO of the next segment's first event_start.
  Head 1 p_win: L2 logistic (StandardScaler, C picked on validation log-loss) and a shallow HistGradientBoosting
          (depth 2-3, >= 50 per leaf, picked on validation log-loss), each sigmoid-calibrated on the calibration fold.
  Head 2 expected_r: HuberRegressor (alpha picked on validation MSE), unweighted.
Policies on each test year, thresholds fixed on the calibration fold: Model 0 (every trade 1x); sizing 1x if the
score >= the calibration median else 0.5x; filter: skip below the calibration 25th percentile.
Expectancy = sum(size * R) / sum(size); its change vs Model 0 gets a trading-day moving-block bootstrap CI.
Caveat: 2025-2026 is the spent holdout; this lab was written after its result was seen.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import DATA, load_m1
from msle import shadow_meta as sm
from msle.features import trading_day_ids

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "out"
TR, HO = OUT / "trades", OUT / "trades_holdout"
SOURCES = {"xau_ny_mom": ("XAUUSD", "five_market__xauusd__1_xau_ny_mom", "holdout_2025_2026__1"),
           "nas100_open_mom": ("USATECHIDXUSD", "five_market__usatechidxusd__2_nas100_open_mom", "holdout_2025_2026__2"),
           "usdjpy_lon_trend_mom": ("USDJPY", "five_market__usdjpy__7_usdjpy_lon_trend_mom", "holdout_2025_2026__7"),
           "eurusd_fade_short": ("EURUSD", "five_market__eurusd__4_eurusd_fade_short", "holdout_2025_2026__4"),
           "gotobi_postfix_short": ("USDJPY", "usdjpy_gotobi__gotobi_postfix_short_20_pip_stop", "holdout_2025_2026__g")}
YEARS = range(2020, 2027)
TEST_YEARS = range(2022, 2027)
EMBARGO = 86400
C_GRID, DEPTHS, ITERS, ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0), (2, 3), (50, 150), (0.1, 1.0, 10.0)
BLOCK, REPS, SEED = 10, 2000, 7


# ---- events ----------------------------------------------------------------------------------------------------
def bars(sym, data_dir=DATA) -> dict:
    m1 = load_m1([Path(data_dir) / f"{sym.lower()}_m1_{y}.parquet" for y in YEARS]).select("ts", "bid_h", "bid_l", "bid_c")
    return {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64),
            **{k: m1[k].to_numpy().astype(np.float64) for k in ("bid_h", "bid_l", "bid_c")}}


def events(data_dir=DATA) -> pd.DataFrame:
    rows, cache = [], {}
    for sid, (sym, ins, hold) in SOURCES.items():
        tr = pd.concat([pd.read_csv(TR / f"{ins}.csv"), pd.read_csv(HO / f"{hold}.csv")], ignore_index=True)
        tr = tr.sort_values("t_in").drop_duplicates("t_in")
        b = cache.setdefault(sym, bars(sym, data_dir))
        for x in tr.itertuples():
            rows.append({"event_id": f"{sid}:{int(x.t_in)}", "strategy_id": sid, "archetype": sm.ARCHETYPE[sid],
                         "symbol": sym, "direction": int(x.side), "event_start": int(x.t_in), "event_end": int(x.t_out),
                         "net_pnl_r": float(x.r), "label": int(x.r > 0),
                         **sm.features(b, int(x.t_in), int(x.side), float(x.R))})
    ev = pd.DataFrame(rows).sort_values("event_start", ignore_index=True)
    ev["year"] = pd.to_datetime(ev["event_start"], unit="s", utc=True).dt.year
    return ev


# ---- purged walk-forward ---------------------------------------------------------------------------------------
def purge(before: pd.DataFrame, after_start: int) -> pd.DataFrame:
    """Drop events of the earlier segment whose interval reaches within EMBARGO of the later segment's start."""
    return before[before["event_end"] < after_start - EMBARGO]


def folds(ev: pd.DataFrame):
    """(test year, fit, val, cal, test): expanding, chronological, every boundary purged + embargoed."""
    for y in TEST_YEARS:
        test = ev[ev["year"] == y]
        if test.empty:
            continue
        train = purge(ev[ev["event_start"] < test["event_start"].min()], int(test["event_start"].min()))
        n = len(train)
        cut1, cut2 = int(n * 0.70), int(n * 0.85)
        val0, cal0 = train.iloc[cut1:cut2], train.iloc[cut2:]
        cal = cal0
        val = purge(val0, int(cal["event_start"].min()))
        fit = purge(train.iloc[:cut1], int(val["event_start"].min()))
        yield y, fit, val, cal, test


# ---- heads -----------------------------------------------------------------------------------------------------
def X_of(df, onehot):
    return np.column_stack([df[sm.FEATURES].to_numpy(float)] + [(df["strategy_id"] == s).to_numpy(float) for s in onehot])


def fit_group(fit, val, cal, onehot) -> dict:
    Xf, Xv, Xc = (X_of(d, onehot) for d in (fit, val, cal))
    yf, yv, yc = fit["label"].to_numpy(), val["label"].to_numpy(), cal["label"].to_numpy()

    def best(cands, score):
        return min(cands, key=score)

    lr = best([make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / c, max_iter=2000)).fit(Xf, yf) for c in C_GRID],
              lambda m: log_loss(yv, m.predict_proba(Xv)[:, 1], labels=[0, 1]))
    gb = best([HistGradientBoostingClassifier(max_depth=d, min_samples_leaf=50, learning_rate=0.05, max_iter=it,
                                              l2_regularization=1.0, random_state=SEED).fit(Xf, yf)
               for d in DEPTHS for it in ITERS], lambda m: log_loss(yv, m.predict_proba(Xv)[:, 1], labels=[0, 1]))
    hu = best([make_pipeline(StandardScaler(), HuberRegressor(alpha=a, max_iter=1000)).fit(Xf, fit["net_pnl_r"]) for a in ALPHAS],
              lambda m: float(np.mean((m.predict(Xv) - val["net_pnl_r"].to_numpy()) ** 2)))
    cal_lr = CalibratedClassifierCV(FrozenEstimator(lr), method="sigmoid").fit(Xc, yc)
    cal_gb = CalibratedClassifierCV(FrozenEstimator(gb), method="sigmoid").fit(Xc, yc)
    sc = {"logreg": cal_lr.predict_proba(Xc)[:, 1], "gbdt": cal_gb.predict_proba(Xc)[:, 1], "huber": hu.predict(Xc)}
    return {"logreg": cal_lr, "gbdt": cal_gb, "huber": hu, "onehot": list(onehot),
            "thresholds": {k: {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25))} for k, v in sc.items()},
            "base_rate": float(np.r_[yf, yv].mean()),
            "picked": {"C": 1 / lr[-1].alpha, "gbdt_depth": gb.max_depth, "gbdt_iter": gb.max_iter, "huber_alpha": hu[-1].alpha}}


def predict(g, df) -> dict:
    X = X_of(df, g["onehot"])
    return {"logreg": g["logreg"].predict_proba(X)[:, 1], "gbdt": g["gbdt"].predict_proba(X)[:, 1], "huber": g["huber"].predict(X)}


# ---- policies and metrics --------------------------------------------------------------------------------------
def sizes(pred: dict, g: dict) -> dict:
    s = {"Model 0": None}
    for k in ("logreg", "gbdt", "huber"):
        th = g["thresholds"][k]
        s[f"size {k}"] = np.where(pred[k] >= th["median"], 1.0, 0.5)
        s[f"filter {k}"] = np.where(pred[k] >= th["q25"], 1.0, 0.0)
    return s


def day_frame(t_in, r, size) -> pd.DataFrame:
    return pd.DataFrame({"day": trading_day_ids(np.asarray(t_in)), "sr": size * r, "s": size, "r": r, "one": 1.0})


def expectancy_ci(df: pd.DataFrame, rng) -> tuple[float, float, float]:
    """Change in expectancy (sum sR / sum s) - (sum R / n), moving-block bootstrap over trading days."""
    d = df.groupby("day")[["sr", "s", "r", "one"]].sum()
    v = d.to_numpy()
    point = v[:, 0].sum() / v[:, 1].sum() - v[:, 2].sum() / v[:, 3].sum() if v[:, 1].sum() else np.nan
    n, k = len(v), max(1, int(np.ceil(len(v) / BLOCK)))
    if n < 2 * BLOCK:
        return point, np.nan, np.nan
    st = rng.integers(0, n - BLOCK + 1, size=(REPS, k))
    idx = (st[:, :, None] + np.arange(BLOCK)).reshape(REPS, -1)[:, :n]
    s = v[idx].sum(axis=1)
    diff = np.where(s[:, 1] > 0, s[:, 0] / np.where(s[:, 1] > 0, s[:, 1], 1), np.nan) - s[:, 2] / s[:, 3]
    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def perf(t_in, r, size) -> dict:
    size = np.ones(len(r)) if size is None else size
    daily = pd.Series(size * r, index=trading_day_ids(np.asarray(t_in))).groupby(level=0).sum()
    days = pd.to_datetime(np.asarray(t_in), unit="s", utc=True)
    bdays = max(1, len(pd.bdate_range(days.min().date(), days.max().date())))
    mu, sd = daily.sum() / bdays, np.sqrt(max((daily ** 2).sum() / bdays - (daily.sum() / bdays) ** 2, 0))
    eq = np.cumsum(daily.to_numpy())
    return {"trades": int((size > 0).sum()), "risk_units": float(size.sum()), "net_R": float((size * r).sum()),
            "exp_R": float((size * r).sum() / size.sum()) if size.sum() else np.nan,
            "sharpe": float(mu / sd * np.sqrt(252)) if sd > 0 else np.nan,
            "mdd_R": float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]))}


def evaluate(oos: pd.DataFrame, label: str, rng) -> pd.DataFrame:
    rows = []
    for pol in ["Model 0"] + [f"{a} {k}" for k in ("logreg", "gbdt", "huber") for a in ("size", "filter")]:
        s = None if pol == "Model 0" else oos[pol].to_numpy()
        row = {"universe": label, "policy": pol, **perf(oos["event_start"], oos["net_pnl_r"].to_numpy(), s)}
        if s is not None:
            pt, lo, hi = expectancy_ci(day_frame(oos["event_start"], oos["net_pnl_r"].to_numpy(), s), rng)
            row.update({"d_exp_R": pt, "ci_lo": lo, "ci_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def calibration(oos: pd.DataFrame, label: str) -> list[dict]:
    y = oos["label"].to_numpy()
    out = [{"universe": label, "head": "base rate (train)", "brier": brier_score_loss(y, oos["p_base"]),
            "log_loss": log_loss(y, oos["p_base"], labels=[0, 1]), "mean_p": float(oos["p_base"].mean()), "win": float(y.mean())}]
    for k in ("logreg", "gbdt"):
        out.append({"universe": label, "head": k, "brier": brier_score_loss(y, oos[f"p_{k}"]),
                    "log_loss": log_loss(y, oos[f"p_{k}"], labels=[0, 1]), "mean_p": float(oos[f"p_{k}"].mean()),
                    "win": float(y.mean())})
    out.append({"universe": label, "head": "huber corr(E[R], R)", "brier": np.nan, "log_loss": np.nan,
                "mean_p": float(np.corrcoef(oos["e_huber"], oos["net_pnl_r"])[0, 1]), "win": np.nan})
    return out


GROUPS = {"momentum_trend": ["xau_ny_mom", "nas100_open_mom", "usdjpy_lon_trend_mom"], "mean_reversion": ["eurusd_fade_short"]}


def walk_forward(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Out-of-sample scores and policy sizes for every test-year event of the scored archetypes."""
    parts, picked = [], {}
    for arch, strats in GROUPS.items():
        e = ev[ev["strategy_id"].isin(strats)].dropna(subset=sm.FEATURES).reset_index(drop=True)
        onehot = strats if len(strats) > 1 else []
        for y, fit, val, cal, test in folds(e):
            g = fit_group(fit, val, cal, onehot)
            p = predict(g, test)
            t = test.copy()
            t["p_logreg"], t["p_gbdt"], t["e_huber"], t["p_base"] = p["logreg"], p["gbdt"], p["huber"], g["base_rate"]
            for k, v in sizes(p, g).items():
                if v is not None:
                    t[k] = v
            t["n_fit"], t["n_val"], t["n_cal"] = len(fit), len(val), len(cal)
            parts.append(t)
            picked[f"{arch} {y}"] = {**g["picked"], "fit/val/cal": f"{len(fit)}/{len(val)}/{len(cal)}"}
    return pd.concat(parts, ignore_index=True), picked


def book1(oos: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Book 1 universe: #2 #7 (pooled model) + #4 (its model) + Gotobi always 1x, test years only."""
    b = oos[oos["strategy_id"].isin(["nas100_open_mom", "usdjpy_lon_trend_mom", "eurusd_fade_short"])]
    g = ev[(ev["strategy_id"] == "gotobi_postfix_short") & ev["year"].isin(list(TEST_YEARS))].copy()
    for c in [c for c in oos.columns if c.startswith(("size ", "filter "))]:
        g[c] = 1.0
    return pd.concat([b, g], ignore_index=True).sort_values("event_start", ignore_index=True)


# ---- freeze ----------------------------------------------------------------------------------------------------
def freeze(ev: pd.DataFrame, summary: dict) -> dict:
    import joblib                                                           # noqa: PLC0415
    import sklearn                                                          # noqa: PLC0415
    groups = {}
    for arch, strats in GROUPS.items():
        e = ev[ev["strategy_id"].isin(strats)].dropna(subset=sm.FEATURES).reset_index(drop=True)
        n = len(e)
        c1, c2 = int(n * 0.70), int(n * 0.85)
        cal = e.iloc[c2:]
        val = purge(e.iloc[c1:c2], int(cal["event_start"].min()))
        fit = purge(e.iloc[:c1], int(val["event_start"].min()))
        g = fit_group(fit, val, cal, strats if len(strats) > 1 else [])
        groups[arch] = {**g, "strategies": strats, "low_sample": arch == "mean_reversion", "n_events": n}
    art = {"version": "shadow_meta_v1", "features": sm.FEATURES, "groups": groups}
    sm.MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(art, sm.MODEL)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    man = {"version": "shadow_meta_v1", "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
           "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "research/meta_label_lab.py",
                                                                          "python/msle/shadow_meta.py")),
           "sha256": hashlib.sha256(sm.MODEL.read_bytes()).hexdigest(), "features": sm.FEATURES,
           "feature_def": "msle/shadow_meta.py features(): BID M1 bars closed by the signal bar open",
           "groups": {a: {"strategies": g["strategies"], "onehot": g["onehot"], "n_events": g["n_events"],
                          "thresholds": g["thresholds"], "picked": {k: float(v) for k, v in g["picked"].items()},
                          "low_sample": g["low_sample"]} for a, g in groups.items()},
           "calendar_flow": "gotobi_postfix_short: features logged, never scored",
           "train_span": [str(pd.to_datetime(ev["event_start"].min(), unit="s").date()),
                          str(pd.to_datetime(ev["event_start"].max(), unit="s").date())],
           "sklearn": sklearn.__version__, "walk_forward": summary,
           "use": "log-only: never changes lots, stops, gates or approval (Co-Pilot fail-open hook)"}
    sm.MANIFEST.write_text(json.dumps(man, indent=1, default=float) + "\n")
    sm.load_model.cache_clear()
    return man


def fmt(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda x: f"{x:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true", help="fit on all events and write models/shadow_meta_v1.*")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    args = ap.parse_args(argv)
    ev = events(args.data_dir)
    print("events:", ev.groupby(["archetype", "strategy_id"]).agg(n=("label", "size"), win=("label", "mean"),
                                                                    net_R=("net_pnl_r", "mean"),
                                                                    no_feat=("atr_percentile", lambda x: int(x.isna().sum()))))
    print("\nfeature means by archetype:\n", ev.groupby("archetype")[sm.FEATURES].mean().round(3).T)
    oos, picked = walk_forward(ev)
    rng = np.random.default_rng(SEED)
    res = pd.concat([evaluate(oos[oos["archetype"] == "momentum_trend"], "momentum_trend #1 #2 #7", rng),
                     evaluate(oos[oos["archetype"] == "mean_reversion"], "#4 alone (low sample)", rng),
                     evaluate(book1(oos, ev), "Book 1 (#2 #7 #4 + Gotobi 1x)", rng)], ignore_index=True)
    cal = pd.DataFrame(calibration(oos[oos["archetype"] == "momentum_trend"], "momentum_trend")
                       + calibration(oos[oos["archetype"] == "mean_reversion"], "#4"))
    by_year = oos.groupby(["archetype", "year"]).apply(
        lambda d: pd.Series({"n": len(d), "R0": d["net_pnl_r"].mean(),
                             "R_size_lr": (d["size logreg"] * d["net_pnl_r"]).sum() / d["size logreg"].sum(),
                             "brier_lr": brier_score_loss(d["label"], d["p_logreg"]),
                             "brier_base": brier_score_loss(d["label"], d["p_base"])}), include_groups=False)
    print(f"\nPURGED WALK-FORWARD (test years {TEST_YEARS.start}-{TEST_YEARS.stop - 1}, expanding; embargo 1 day)")
    print(fmt(res))
    print("\nCalibration (OOS):\n" + fmt(cal))
    print("\nBy test year:\n" + by_year.round(3).to_string())
    print("\nPicked hyperparameters per fold:\n" + pd.DataFrame(picked).T.to_string())
    summary = {"policies": res.to_dict("records"), "calibration": cal.to_dict("records")}
    (OUT / "meta_label_walk_forward.json").write_text(json.dumps(summary, indent=1, default=float))
    if args.freeze:
        man = freeze(ev, summary)
        print(f"\nfroze {sm.MODEL.relative_to(ROOT)} sha256 {man['sha256'][:16]} (commit {man['git_commit'][:7]}"
              f"{', lab uncommitted' if man['git_dirty'] else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
