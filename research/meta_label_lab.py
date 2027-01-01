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
    cols = ("bid_o", "bid_h", "bid_l", "bid_c")
    m1 = load_m1([Path(data_dir) / f"{sym.lower()}_m1_{y}.parquet" for y in YEARS]).select("ts", *cols)
    return {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64),
            **{k: m1[k].to_numpy().astype(np.float64) for k in cols}}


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


# ==== v2 ablation: ML additions & overfitting audit (research only; never changes Model 0 or the v1 artifact) ====
# Pre-declared (2027-01-01, before any v2 result was seen). Blocks, computed from BID M1 bars closed by event_start:
#   cross_asset:  usd_impulse_1h / _4h = side * usd_sign(symbol) * mean(-z(EURUSD), +z(USDJPY)), z = close-to-close
#                 return over 1 h (4 h) / H1 ATR14 (x sqrt(4) for 4 h); usd_sign: USDJPY +1, XAUUSD / EURUSD /
#                 USATECHIDXUSD -1 (a long in them is short USD).
#                 nas_risk_sentiment_4h = side * risk_beta(symbol) * z_4h(USATECHIDXUSD); risk_beta: XAUUSD -1
#                 (haven), the others +1.
#                 cross_market_vol_sync = mean H1-ATR percentile (as v1 atr_percentile) over the 4 symbols.
#                 A symbol whose last bar is > 3 h old (closed market) drops out; a feature with no input = 0
#                 (vol_sync 0.5).
#   structure_exhaustion (NY trading day, 17:00 ET reset; ATR14 = daily ATR of the 14 completed days before):
#                 prev_day_range_atr, intraday_range_used_atr (session high - low up to entry),
#                 overnight_gap_atr = side * (session open - prior close) / ATR14, is_monday, is_friday,
#                 is_month_end_window (the trading date is one of its month's last 3 weekdays).
# Sets: v1_base, v2_cross_asset, v2_structure, v2_combined (C grid / 10 = strong L2). Models: calibrated L2 logistic,
# HistGradientBoosting (depth 2, >= 60 per leaf, 50 / 150 iterations), Huber E[R]. Policies (thresholds and
# normalisation on each fold's calibration segment): half_bottom_q (0.5x bottom quartile), risk_neutral_tier
# (0.70x bottom quartile / 1.10x rest, scaled to mean 1.00x), risk_neutral_continuous (clip(1 + 0.35 z(E[R]),
# 0.65, 1.35), scaled to mean 1.00x). Validation: expanding purged walk-forward 2022-2026 and CPCV (6 time
# blocks, 2 test blocks = 15 splits, purge + 1-day embargo on both sides of every test block). PBO: share of
# CPCV splits where the in-sample-best config ranks in the bottom half out of sample. DSR: Bailey / Lopez de Prado,
# on the daily (policy - Model 0) R series, N_trials = every config x universe in this study.
import itertools                                                              # noqa: E402

from scipy import stats                                                       # noqa: E402
from sklearn.metrics import average_precision_score                           # noqa: E402

CROSS = ["usd_impulse_1h", "usd_impulse_4h", "nas_risk_sentiment_4h", "cross_market_vol_sync"]
STRUCT = ["prev_day_range_atr", "intraday_range_used_atr", "overnight_gap_atr", "is_monday", "is_friday",
          "is_month_end_window"]
SETS = {"v1_base": sm.FEATURES, "v2_cross_asset": sm.FEATURES + CROSS, "v2_structure": sm.FEATURES + STRUCT,
        "v2_combined": sm.FEATURES + CROSS + STRUCT}
SYMS4 = ("XAUUSD", "EURUSD", "USATECHIDXUSD", "USDJPY")
USD_SIGN = {"USDJPY": 1.0, "XAUUSD": -1.0, "EURUSD": -1.0, "USATECHIDXUSD": -1.0}
RISK_BETA = {"XAUUSD": -1.0, "EURUSD": 1.0, "USATECHIDXUSD": 1.0, "USDJPY": 1.0}
STALE_S = 3 * 3600
POLICIES = ["half_bottom_q logreg", "half_bottom_q gbdt", "half_bottom_q huber", "risk_neutral_tier logreg",
            "risk_neutral_tier gbdt", "risk_neutral_tier huber", "risk_neutral_continuous huber"]
CPCV_N, CPCV_K = 6, 2


def h1_table(b) -> dict:
    """Hourly (UTC) bars of the M1 series: hour end time, close, ATR14 and its rank in the last 240 values."""
    hr = b["ts"] // 3600
    st = np.flatnonzero(np.r_[True, np.diff(hr) != 0])
    H, L = np.maximum.reduceat(b["bid_h"], st), np.minimum.reduceat(b["bid_l"], st)
    C = b["bid_c"][np.r_[st[1:] - 1, len(hr) - 1]]
    tr = np.r_[np.nan, np.maximum(H[1:] - L[1:], np.maximum(abs(H[1:] - C[:-1]), abs(L[1:] - C[:-1])))]
    atr = pd.Series(tr).rolling(sm.ATR_N).mean()
    pct = atr.rolling(sm.RANK_N).rank(method="max", pct=True)
    return {"end": (hr[st] + 1) * 3600, "atr": atr.to_numpy(), "pct": pct.to_numpy()}


def day_table(b) -> dict:
    day = trading_day_ids(b["ts"])
    st = np.flatnonzero(np.r_[True, np.diff(day) != 0])
    H, L = np.maximum.reduceat(b["bid_h"], st), np.minimum.reduceat(b["bid_l"], st)
    O, C = b["bid_o"][st], b["bid_c"][np.r_[st[1:] - 1, len(day) - 1]]
    tr = np.r_[H[0] - L[0], np.maximum(H[1:] - L[1:], np.maximum(abs(H[1:] - C[:-1]), abs(L[1:] - C[:-1])))]
    return {"day": day[st], "first": st, "H": H, "L": L, "O": O, "C": C,
            "atr": pd.Series(tr).rolling(14).mean().to_numpy()}


def close_at(b, t) -> tuple[float, int]:
    """Last close of a bar closed by t, and that bar's open time (np.nan, 0 if none)."""
    j = int(np.searchsorted(b["ts"], t - 60, side="right"))
    return (float(b["bid_c"][j - 1]), int(b["ts"][j - 1])) if j else (np.nan, 0)


def z_ret(b, h1, t, hours) -> float:
    c, tc = close_at(b, t)
    c0, t0 = close_at(b, t - hours * 3600)
    k = int(np.searchsorted(h1["end"], t, side="right")) - 1                  # last complete hour
    a = h1["atr"][k] if k >= 0 else np.nan
    if not (t - tc <= STALE_S and tc - t0 >= hours * 3600 - STALE_S and a > 0):
        return np.nan
    return float((c - c0) / (a * np.sqrt(hours)))


def atr_pct(h1, b, t) -> float:
    k = int(np.searchsorted(h1["end"], t, side="right")) - 1
    _, tc = close_at(b, t)
    return float(h1["pct"][k]) if k >= 0 and t - tc <= STALE_S else np.nan


def month_end_window(d) -> bool:
    last = pd.Timestamp(d) + pd.offsets.MonthEnd(0)
    return pd.Timestamp(d) in set(pd.bdate_range(last.replace(day=1), last)[-3:])


def v2_features(sym, side, t, B, H1, D) -> dict:
    """The 10 v2 features of one event (strictly from bars closed by t)."""
    zs = {s: (z_ret(B[s], H1[s], t, 1), z_ret(B[s], H1[s], t, 4)) for s in ("EURUSD", "USDJPY", "USATECHIDXUSD")}
    imp = lambda i: np.nanmean([-zs["EURUSD"][i], zs["USDJPY"][i]]) if np.isfinite([zs["EURUSD"][i], zs["USDJPY"][i]]).any() else 0.0  # noqa: E731
    vs = [atr_pct(H1[s], B[s], t) for s in SYMS4]
    b, d = B[sym], D[sym]
    did = int(trading_day_ids(np.array([t]))[0])
    k = int(np.searchsorted(d["day"], did))
    j = int(np.searchsorted(b["ts"], t - 60, side="right"))
    out = {"usd_impulse_1h": side * USD_SIGN[sym] * imp(0), "usd_impulse_4h": side * USD_SIGN[sym] * imp(1),
           "nas_risk_sentiment_4h": side * RISK_BETA[sym] * (zs["USATECHIDXUSD"][1] if np.isfinite(zs["USATECHIDXUSD"][1]) else 0.0),
           "cross_market_vol_sync": float(np.nanmean(vs)) if np.isfinite(vs).any() else 0.5}
    if k < 15 or k >= len(d["day"]) or d["day"][k] != did or not d["atr"][k - 1] > 0:
        return {**out, **dict.fromkeys(STRUCT, np.nan)}
    atr = d["atr"][k - 1]
    f0 = d["first"][k]
    intr = (b["bid_h"][f0:j].max() - b["bid_l"][f0:j].min()) / atr if j > f0 else 0.0
    date = (datetime.fromtimestamp(t, UTC).astimezone(sm_et()) + pd.Timedelta(hours=7)).date()
    return {**out, "prev_day_range_atr": float((d["H"][k - 1] - d["L"][k - 1]) / atr),
            "intraday_range_used_atr": float(intr), "overnight_gap_atr": float(side * (d["O"][k] - d["C"][k - 1]) / atr),
            "is_monday": float(date.weekday() == 0), "is_friday": float(date.weekday() == 4),
            "is_month_end_window": float(month_end_window(date))}


def sm_et():
    from msle.features import NY                                             # noqa: PLC0415
    return NY


def events_v2(ev: pd.DataFrame, data_dir=DATA) -> pd.DataFrame:
    B = {s: bars(s, data_dir) for s in SYMS4}
    H1, D = {s: h1_table(B[s]) for s in SYMS4}, {s: day_table(B[s]) for s in SYMS4}
    rows = [v2_features(r.symbol, r.direction, r.event_start, B, H1, D) for r in ev.itertuples()]
    return pd.concat([ev.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# ---- v2 models / policies ----------------------------------------------------------------------------------------
def X2(df, onehot, feats):
    return np.column_stack([df[feats].to_numpy(float)] + [(df["strategy_id"] == s).to_numpy(float) for s in onehot])


def fit_v2(fit, val, cal, onehot, feats, strong) -> dict:
    Xf, Xv, Xc = (X2(d, onehot, feats) for d in (fit, val, cal))
    yf, yv, yc = fit["label"].to_numpy(), val["label"].to_numpy(), cal["label"].to_numpy()
    ll = lambda m: log_loss(yv, m.predict_proba(Xv)[:, 1], labels=[0, 1])      # noqa: E731
    grid = [c / 10 for c in C_GRID] if strong else C_GRID
    lr = min((make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / c, max_iter=3000)).fit(Xf, yf) for c in grid), key=ll)
    gb = min((HistGradientBoostingClassifier(max_depth=2, min_samples_leaf=60, learning_rate=0.05, max_iter=it,
                                             l2_regularization=1.0, random_state=SEED).fit(Xf, yf) for it in ITERS), key=ll)
    hu = min((make_pipeline(StandardScaler(), HuberRegressor(alpha=a * (10 if strong else 1), max_iter=2000))
              .fit(Xf, fit["net_pnl_r"]) for a in ALPHAS),
             key=lambda m: float(np.mean((m.predict(Xv) - val["net_pnl_r"].to_numpy()) ** 2)))
    g = {"logreg": CalibratedClassifierCV(FrozenEstimator(lr), method="sigmoid").fit(Xc, yc),
         "gbdt": CalibratedClassifierCV(FrozenEstimator(gb), method="sigmoid").fit(Xc, yc), "huber": hu,
         "onehot": list(onehot), "feats": feats, "base_rate": float(np.r_[yf, yv].mean())}
    sc = scores2(g, cal)
    g["cal"] = {k: {"q25": float(np.quantile(v, 0.25)), "mean": float(np.mean(v)), "std": float(np.std(v)) or 1.0}
                for k, v in sc.items()}
    g["norm"] = {p: 1.0 / float(np.mean(raw_size(p, sc, g))) for p in POLICIES}
    return g


def scores2(g, df) -> dict:
    X = X2(df, g["onehot"], g["feats"])
    return {"logreg": g["logreg"].predict_proba(X)[:, 1], "gbdt": g["gbdt"].predict_proba(X)[:, 1], "huber": g["huber"].predict(X)}


def raw_size(pol, sc, g) -> np.ndarray:
    kind, head = pol.rsplit(" ", 1)
    s, c = sc[head], g["cal"][head]
    if kind == "half_bottom_q":
        return np.where(s < c["q25"], 0.5, 1.0)
    if kind == "risk_neutral_tier":
        return np.where(s < c["q25"], 0.70, 1.10)
    return np.clip(1 + 0.35 * (s - c["mean"]) / c["std"], 0.65, 1.35)


def size2(pol, sc, g) -> np.ndarray:
    w = raw_size(pol, sc, g)
    return w * g["norm"][pol] if pol.startswith("risk_neutral") else w


def frame_scores(g, df, tag="") -> pd.DataFrame:
    sc = scores2(g, df)
    out = pd.DataFrame({"event_id": df["event_id"].to_numpy(), "p_logreg": sc["logreg"], "p_gbdt": sc["gbdt"],
                        "e_huber": sc["huber"], "p_base": g["base_rate"]})
    for p in POLICIES:
        out[p] = size2(p, sc, g)
    return out


def segments(train: pd.DataFrame):
    """fit / val / cal (70 / 15 / 15, chronological, purged) of a training set."""
    train = train.sort_values("event_start")
    n = len(train)
    c1, c2 = int(n * 0.70), int(n * 0.85)
    cal = train.iloc[c2:]
    val = purge(train.iloc[c1:c2], int(cal["event_start"].min()))
    fit = purge(train.iloc[:c1], int(val["event_start"].min()))
    return fit, val, cal


def cpcv_splits(times: np.ndarray):
    """(train mask fn, test block ids) for the 15 CPCV splits: 6 equal-count time blocks, 2 test blocks each."""
    edges = np.quantile(times, np.linspace(0, 1, CPCV_N + 1))
    edges[-1] += 1
    return edges, list(itertools.combinations(range(CPCV_N), CPCV_K))


def cpcv_train_test(df, edges, test_blocks):
    blk = np.clip(np.searchsorted(edges, df["event_start"].to_numpy(), side="right") - 1, 0, CPCV_N - 1)
    test = df[np.isin(blk, test_blocks)]
    train = df[~np.isin(blk, test_blocks)]
    for b_ in test_blocks:                                                   # purge + embargo around each test block
        tb = df[blk == b_]
        if len(tb):
            a, z = tb["event_start"].min(), tb["event_end"].max()
            train = train[(train["event_end"] < a - EMBARGO) | (train["event_start"] > z + EMBARGO)]
    return train, test


GROUPS_V2 = {"momentum": ["xau_ny_mom", "nas100_open_mom", "usdjpy_lon_trend_mom"], "#4": ["eurusd_fade_short"]}


def run_v2(ev2: pd.DataFrame):
    """Walk-forward OOS sizes per set / policy, and CPCV IS / OOS delta-expectancy per split."""
    wf, cp_rows = {}, []
    edges, combos = cpcv_splits(ev2[ev2["strategy_id"] != "gotobi_postfix_short"]["event_start"].to_numpy())
    for st, feats in SETS.items():
        strong = st == "v2_combined"
        parts = []
        for grp, strats in GROUPS_V2.items():
            e = ev2[ev2["strategy_id"].isin(strats)].dropna(subset=feats).reset_index(drop=True)
            onehot = strats if len(strats) > 1 else []
            for _, fit, val, cal, test in folds(e):
                g = fit_v2(fit, val, cal, onehot, feats, strong)
                parts.append(frame_scores(g, test).assign(group=grp))
            for i, tb in enumerate(combos):
                train, test = cpcv_train_test(e, edges, tb)
                g = fit_v2(*segments(train), onehot, feats, strong)
                for seg, d in (("IS", train), ("OOS", test)):
                    f = frame_scores(g, d).merge(d[["event_id", "event_start", "net_pnl_r", "strategy_id"]], on="event_id")
                    for p in POLICIES:
                        cp_rows.append({"set": st, "group": grp, "split": i, "seg": seg, "policy": p,
                                        "d_exp": d_exp(f["net_pnl_r"].to_numpy(), f[p].to_numpy())})
        wf[st] = pd.concat(parts, ignore_index=True)
    return wf, pd.DataFrame(cp_rows)


def d_exp(r, s) -> float:
    return float((s * r).sum() / s.sum() - r.mean()) if s.sum() > 0 else np.nan


def pbo(cp: pd.DataFrame, group: str, sets=None) -> float:
    """CSCV PBO over the configs (set x policy) of one group: share of splits whose IS-best is below the OOS median."""
    d = cp[cp["group"] == group]
    if sets:
        d = d[d["set"].isin(sets)]
    lam = []
    for _, sp in d.groupby("split"):
        is_ = sp[sp["seg"] == "IS"].set_index(["set", "policy"])["d_exp"]
        oos = sp[sp["seg"] == "OOS"].set_index(["set", "policy"])["d_exp"]
        best = is_.idxmax()
        rank = (oos.rank(method="average")[best]) / (len(oos) + 1)           # relative rank in (0, 1)
        lam.append(np.log(rank / (1 - rank)))
    return float(np.mean(np.array(lam) <= 0)) if lam else np.nan


def daily_delta(t_in, r, s) -> np.ndarray:
    """Daily (policy - Model 0) R over every weekday of the span."""
    day = pd.to_datetime(trading_day_ids(np.asarray(t_in)) * 86400, unit="s").normalize()
    d = pd.Series((s - 1.0) * r, index=day).groupby(level=0).sum()
    idx = pd.bdate_range(d.index.min(), d.index.max())
    return d.reindex(idx, fill_value=0.0).to_numpy()


def dsr(x: np.ndarray, sr_all: np.ndarray) -> float:
    """Deflated Sharpe (per-period SR of x vs the expected max SR of len(sr_all) trials under H0)."""
    n, T = len(sr_all), len(x)
    sd = x.std(ddof=1)
    if T < 30 or not sd > 0:
        return np.nan
    sr = x.mean() / sd
    g = 0.5772156649
    sr0 = np.sqrt(np.var(sr_all, ddof=1)) * ((1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * np.e)))
    sk, ku = stats.skew(x), stats.kurtosis(x, fisher=False)
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(T - 1) / np.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr ** 2))))


def universes(ev2, wf_set: pd.DataFrame) -> dict:
    """OOS event frames (with sizes) per universe: momentum, #4, Book 1 (#2 #7 #4 + Gotobi 1x)."""
    o = ev2.merge(wf_set, on="event_id")
    got = ev2[(ev2["strategy_id"] == "gotobi_postfix_short") & ev2["year"].isin(list(TEST_YEARS))].copy()
    for p in POLICIES:
        got[p] = 1.0
    b1 = pd.concat([o[o["strategy_id"].isin(["nas100_open_mom", "usdjpy_lon_trend_mom", "eurusd_fade_short"])], got],
                   ignore_index=True)
    return {"Momentum #1/#2/#7": o[o["group"] == "momentum"], "#4": o[o["group"] == "#4"],
            "Book 1": b1.sort_values("event_start", ignore_index=True)}


def ablation_tables(ev2, wf, cp, rng):
    q_rows, p_rows, deltas = [], [], {}
    for st in SETS:
        U = universes(ev2, wf[st])
        for grp, lab_ in (("momentum", "Momentum #1/#2/#7"), ("#4", "#4")):
            u = U[lab_]
            y = u["label"].to_numpy()
            row = {"set": st, "universe": lab_, "n": len(u), "brier_base": brier_score_loss(y, u["p_base"]),
                   "logloss_base": log_loss(y, u["p_base"], labels=[0, 1]), "pr_auc_base": float(y.mean())}
            for h in ("logreg", "gbdt"):
                row |= {f"brier_{h}": brier_score_loss(y, u[f"p_{h}"]), f"logloss_{h}": log_loss(y, u[f"p_{h}"], labels=[0, 1]),
                        f"pr_auc_{h}": average_precision_score(y, u[f"p_{h}"])}
            row["spearman_E[R]"] = float(stats.spearmanr(u["e_huber"], u["net_pnl_r"]).statistic)
            row["PBO_set"] = pbo(cp, grp, [st])
            q_rows.append(row)
        for ulab, u in U.items():
            r, t = u["net_pnl_r"].to_numpy(), u["event_start"].to_numpy()
            m0 = perf(t, r, None)
            p_rows.append({"universe": ulab, "set": st, "policy": "Model 0", "net_R": m0["net_R"], "mean_risk": 1.0,
                           "exp_R": m0["exp_R"], "sharpe": m0["sharpe"], "mdd_R": m0["mdd_R"]})
            for p in POLICIES:
                s = u[p].to_numpy()
                m = perf(t, r, s)
                pt, lo, hi = expectancy_ci(day_frame(t, r, s), rng)
                deltas[(ulab, st, p)] = daily_delta(t, r, s)
                p_rows.append({"universe": ulab, "set": st, "policy": p, "net_R": m["net_R"], "mean_risk": float(s.mean()),
                               "exp_R": m["exp_R"], "sharpe": m["sharpe"], "mdd_R": m["mdd_R"], "d_exp_R": pt,
                               "ci_lo": lo, "ci_hi": hi})
    P = pd.DataFrame(p_rows).drop_duplicates(["universe", "set", "policy"])
    P = P[~((P["policy"] == "Model 0") & (P["set"] != "v1_base"))].reset_index(drop=True)
    P.loc[P["policy"] == "Model 0", "set"] = "-"
    srs = np.array([x.mean() / x.std(ddof=1) for x in deltas.values() if x.std(ddof=1) > 0])
    P["DSR"] = [dsr(deltas[(u_, s_, p_)], srs) if p_ != "Model 0" else np.nan for u_, s_, p_ in
                P[["universe", "set", "policy"]].itertuples(index=False)]
    Q = pd.DataFrame(q_rows)
    study = {"N_trials": len(deltas), "PBO momentum (28 configs)": pbo(cp, "momentum"), "PBO #4 (28 configs)": pbo(cp, "#4"),
             "CPCV splits": int(cp["split"].nunique())}
    return Q, P, study


def prop_check(ev2, wf, P, data_dir=DATA) -> pd.DataFrame:
    """prop_sim on 2022-01-01..2026-12-29 (the OOS years): Model 0 vs the best risk-neutral Book 1 policy."""
    import tempfile                                                          # noqa: PLC0415

    import prop_sim as ps                                                    # noqa: PLC0415
    import run_holdout_2025_2026 as rh                                       # noqa: PLC0415
    rn = P[(P["universe"] == "Book 1") & P["policy"].str.startswith("risk_neutral")].sort_values("d_exp_R", ascending=False)
    best = rn.iloc[0]
    W = rh.Window("oos", rh.date(2022, 1, 1), rh.date(2026, 12, 29), rh.date(2021, 12, 1), False)
    data = {s: rh.arrays(rh.load(s, W, data_dir)) for s in SYMS4}
    sizes = ev2[["event_id", "strategy_id", "event_start"]].merge(wf[best["set"]][["event_id", best["policy"]]],
                                                                   on="event_id", how="left")
    mult = {(r.strategy_id, int(r.event_start)): (r[3] if np.isfinite(r[3]) else 1.0) for r in sizes.itertuples(index=False)}
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for sid, (sym, ins, hold) in SOURCES.items():
            df = pd.concat([pd.read_csv(TR / f"{ins}.csv"), pd.read_csv(HO / f"{hold}.csv")]).drop_duplicates("t_in")
            df.to_csv(Path(td) / f"all__{sid}.csv", index=False)
            (Path(td) / f"all__{sid}.json").write_text(json.dumps({"symbol": sym}))
        seal, load_, book_ = ps.SEAL, ps._load, ps.book
        ps.SEAL, ps._load = 2 ** 40, (lambda sym, data_dir=None: data[sym])
        ps.paths_of.cache_clear()
        try:
            for pol_name, use in (("Model 0", False), (f"{best['set']} / {best['policy']}", True)):
                def book(risk, rules, trades_dir=ps.TRADES, start=None, end=None, data_dir=None, _use=use):
                    tr = book_(risk, rules, trades_dir, start, end, data_dir)
                    if _use:
                        m = [mult.get((n.split("__", 1)[1], int(t)), 1.0) for n, t in zip(tr["name"], tr["t_in"])]
                        tr["risk_pct"] = tr["risk_pct"] * np.array(m)
                    return tr
                ps.book = book
                s0, s1 = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp()), int(datetime(2026, 12, 29, tzinfo=UTC).timestamp())
                for lab_, keys, preset, over in (
                        ("Book 1 Alpha $2.5K 0.25% + $14.50 cap", ["eurusd_fade_short", "nas100_open_mom", "usdjpy_lon_trend_mom",
                         "gotobi_postfix_short"], "Alpha Direct $2.5K", {"risk_pct": 0.25, "daily_profit_cap_usd": 14.5}),
                        ("Book 2 FP 2-Step eval 0.50%", ["xau_ny_mom", "eurusd_fade_short", "nas100_open_mom",
                         "usdjpy_lon_trend_mom", "gotobi_postfix_short"], "FundingPips 2-Step Std", {"risk_pct": 0.50}),
                        ("Book 2 FP 2-Step funded 0.35%", ["xau_ny_mom", "eurusd_fade_short", "nas100_open_mom",
                         "usdjpy_lon_trend_mom", "gotobi_postfix_short"], "FundingPips 2-Step Std",
                         {"risk_pct": 0.35, "eval_phases": 0})):
                    o = ps.run({f"all__{k}": None for k in keys}, ps.rules_of({**over, "daily_loss_base": "day_start"}, preset),
                               s0, s1, trades_dir=Path(td))
                    rows.append({"account": lab_, "policy": pol_name, "starts": o.get("starts"),
                                 "pass_%": o.get("phase2_pass_%"), "payout_%": o.get("payout_%"),
                                 "breach_%": sum((o.get(k) or 0) for k in ("breach_daily_%", "breach_dd_%", "breach_asset_%")),
                                 "days_to_pass_med": o.get("days_to_pass_med"), "days_to_payout_med": o.get("days_to_payout_med"),
                                 "full_return_%": o.get("full_return_%")})
        finally:
            ps.SEAL, ps._load, ps.book = seal, load_, book_
            ps.paths_of.cache_clear()
    return pd.DataFrame(rows), best


def md_table(df: pd.DataFrame) -> str:
    cell = lambda v: f"{v:.3f}" if isinstance(v, float | np.floating) else str(v)   # noqa: E731
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)])


def ablation_v2(data_dir=DATA) -> str:
    rng = np.random.default_rng(SEED)
    ev = events(data_dir)
    ev2 = events_v2(ev, data_dir)
    nan = {f: int(ev2[f].isna().sum()) for f in CROSS + STRUCT}
    ev2 = ev2.dropna(subset=sm.FEATURES + STRUCT).reset_index(drop=True)
    wf, cp = run_v2(ev2)
    Q, P, study = ablation_tables(ev2, wf, cp, rng)
    prop, best = prop_check(ev2, wf, P, data_dir)
    rn_b1 = P[(P["universe"] == "Book 1") & P["policy"].str.startswith("risk_neutral")]
    winners = rn_b1[(rn_b1["ci_lo"] > 0) & (rn_b1["DSR"] > 0.95)]
    gate = ("no policy passes (needs Exp R CI > 0 or Brier < base rate, PBO < 0.25, DSR > 0.95, payout speed kept)"
            if winners.empty else f"candidates: {winners[['set', 'policy']].to_dict('records')}")
    txt = ["# ML additions & overfitting audit (v2 ablation)", "",
           f"generated {datetime.now(UTC).isoformat(timespec='seconds')}; events {len(ev2)} (Gotobi 1x, unscored); "
           f"pre-declared blocks / sets / models / policies (see meta_label_lab.py v2 header)", "",
           f"Study: {study}; v2 feature NaNs (dropped or neutral-filled): {nan}", "",
           "## 1. Model quality & overfitting (walk-forward OOS 2022-2026; PBO from CPCV)", "", md_table(Q), "",
           "## 2. Risk-neutral expectancy & Sharpe vs Model 0 (walk-forward OOS; d_exp_R CI = day-block bootstrap; "
           f"DSR on daily policy - Model 0 R, N_trials = {study['N_trials']})", "", md_table(P), "",
           f"## 3. Prop-sim reality check, 2022-2026 OOS (top risk-neutral Book 1 policy: {best['set']} / {best['policy']}, "
           f"d_exp_R {best['d_exp_R']:+.3f} [{best['ci_lo']:+.3f}, {best['ci_hi']:+.3f}], DSR {best['DSR']:.3f})", "",
           md_table(prop), "", f"## Verdict: {gate}", ""]
    out = "\n".join(txt)
    (OUT / "ml_ablation_v2_report.md").write_text(out)
    return out


def fmt(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda x: f"{x:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true", help="fit on all events and write models/shadow_meta_v1.*")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--ablation-v2", action="store_true", help="the pre-declared v2 ablation (writes the report only)")
    args = ap.parse_args(argv)
    if args.ablation_v2:
        print(ablation_v2(args.data_dir))
        return 0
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
