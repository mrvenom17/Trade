"""Shadow meta-labeler: log-only scores beside Co-Pilot tickets. It never changes a lot, stop, gate or approval.

Features (7, causal, sign-aligned: positive = in the trade's direction), computed at the signal bar's open t from
BID M1 bars that closed by t (bar open <= t - 60), the same function in research (meta_label_lab) and live:
  atr_percentile        H1 ATR14 now, ranked in its last 240 complete-hour values (0..1)
  volatility_ratio      std of 1-min log returns, last 60 / last 1440 bars
  trend_efficiency      side * (c - c[-60]) / sum |dc| over the last 60 bars
  range_position        side * (2 * (c - low) / (high - low) - 1), high / low of the last 1440 bars
  stop_distance_atr     stop distance / H1 ATR14
  aligned_return_15     side * (c - c[-15]) / H1 ATR14
  aligned_ema_dist_atr  side * (c - EMA60 over the last 1440 closes) / H1 ATR14
No spread feature: 2020-2024 XAUUSD / EURUSD history is bid-only (modelled spread). The live spread is logged.
Windows count bars, not minutes (weekend gaps skipped). H1 bars come from at most 28 days before t (the live feed
holds 30). The log is data/shadow_meta_log.jsonl: one pre_trade record per ticket, before the outcome is known,
and an outcome record when the position is logged closed.
"""
import hashlib
import json
import logging
import os
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger("msle.shadow_meta")
ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "shadow_meta_v1.joblib"
MANIFEST = ROOT / "models" / "shadow_meta_v1_manifest.json"
LOG = ROOT / "data" / "shadow_meta_log.jsonl"
FEATURES = ["atr_percentile", "volatility_ratio", "trend_efficiency", "range_position", "stop_distance_atr",
            "aligned_return_15", "aligned_ema_dist_atr"]
ARCHETYPE = {"xau_ny_mom": "momentum_trend", "nas100_open_mom": "momentum_trend", "usdjpy_lon_trend_mom": "momentum_trend",
             "eurusd_fade_short": "mean_reversion", "gotobi_postfix_short": "calendar_flow"}
M1_WIN, ATR_N, RANK_N, H1_DAYS, EMA_N = 1440, 14, 240, 28, 60
_A = 2 / (EMA_N + 1)
_EMA_W = _A * (1 - _A) ** np.arange(M1_WIN - 1)[::-1]                   # weights of x[1..], oldest first
_EMA_SEED = (1 - _A) ** (M1_WIN - 1)                                      # weight of x[0] (EMA seeded at x[0])


def features(b: dict, t: int, side: int, stop_dist: float) -> dict:
    """The 7 features for a trade signalled at bar open t (UTC s). NaN where history is too short."""
    nan = dict.fromkeys(FEATURES, float("nan"))
    ts = b["ts"]
    j = int(np.searchsorted(ts, t - 60, side="right"))                    # bars [.., j) closed by t
    if j < M1_WIN + 1:
        return nan
    c = np.asarray(b["bid_c"][j - M1_WIN - 1:j], float)
    hi, lo = float(np.max(b["bid_h"][j - M1_WIN:j])), float(np.min(b["bid_l"][j - M1_WIN:j]))
    i0 = int(np.searchsorted(ts, t - H1_DAYS * 86400))
    hr = ts[i0:j] // 3600
    keep = (hr + 1) * 3600 <= t                                            # complete hours only
    hr = hr[keep]
    if len(hr) < 2:
        return nan
    H, L, C = (np.asarray(b[k][i0:j], float)[keep] for k in ("bid_h", "bid_l", "bid_c"))
    st = np.flatnonzero(np.r_[True, np.diff(hr) != 0])
    Hh, Lh, Ch = np.maximum.reduceat(H, st), np.minimum.reduceat(L, st), C[np.r_[st[1:] - 1, len(C) - 1]]
    tr = np.maximum(Hh[1:] - Lh[1:], np.maximum(abs(Hh[1:] - Ch[:-1]), abs(Lh[1:] - Ch[:-1])))
    if len(tr) < ATR_N + RANK_N - 1:
        return nan
    atr = np.convolve(tr, np.ones(ATR_N) / ATR_N, "valid")[-RANK_N:]
    a = float(atr[-1])
    if not a > 0 or not hi > lo:
        return nan
    x, d = c[1:], np.abs(np.diff(c[-61:]))
    r = np.diff(np.log(c))
    ema = float(_EMA_SEED * x[0] + _EMA_W @ x[1:]) if len(x) == M1_WIN else np.nan
    s = 1.0 if side > 0 else -1.0
    return {"atr_percentile": float(np.mean(atr <= a)),
            "volatility_ratio": float(np.std(r[-60:]) / np.std(r)) if np.std(r) > 0 else np.nan,
            "trend_efficiency": float(s * (c[-1] - c[-61]) / d.sum()) if d.sum() > 0 else 0.0,
            "range_position": float(s * (2 * (c[-1] - lo) / (hi - lo) - 1)),
            "stop_distance_atr": float(stop_dist / a),
            "aligned_return_15": float(s * (c[-1] - c[-16]) / a),
            "aligned_ema_dist_atr": float(s * (c[-1] - ema) / a)}


def design(feats: dict, strategy: str, group: dict) -> np.ndarray:
    """One row: the 7 features, then the group's strategy one-hot (pooled momentum_trend only)."""
    return np.array([[feats[k] for k in FEATURES] + [float(strategy == s) for s in group["onehot"]]], float)


@lru_cache(maxsize=1)
def load_model(path: str = str(MODEL)) -> dict:
    import joblib                                                           # noqa: PLC0415
    art = joblib.load(path)
    if MANIFEST.exists() and Path(path) == MODEL:
        want = json.loads(MANIFEST.read_text())["sha256"]
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != want:
            raise ValueError("shadow model sha256 does not match its manifest")
    return art


def score(strategy: str, feats: dict, art: dict | None = None) -> dict | None:
    """p_win (calibrated logistic + GBDT) and E[R] for scored archetypes; None for calendar_flow (log only)."""
    art = art or load_model()
    g = art["groups"].get(ARCHETYPE.get(strategy, ""))
    if g is None or strategy not in g["strategies"]:
        return None
    if not all(np.isfinite(feats[k]) for k in FEATURES):
        return {"p_win_logreg": None, "p_win_gbdt": None, "expected_r": None, "note": "insufficient history"}
    X = design(feats, strategy, g)
    return {"p_win_logreg": float(g["logreg"].predict_proba(X)[0, 1]), "p_win_gbdt": float(g["gbdt"].predict_proba(X)[0, 1]),
            "expected_r": float(g["huber"].predict(X)[0]), "low_sample": bool(g.get("low_sample"))}


def _log_path() -> Path:
    return Path(os.environ.get("MSLE_SHADOW_LOG", LOG))


@lru_cache(maxsize=4)
def _logged(path: str) -> set:
    p = Path(path)
    return {json.loads(x)["ticket_id"] for x in p.read_text().splitlines() if x.strip()
            and json.loads(x)["kind"] == "pre_trade"} if p.exists() else set()


def _append(rec: dict) -> None:
    p = _log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def observe(t: dict, b: dict, quote: dict | None, point: float, write: bool) -> dict:
    """Score an entry ticket; append its pre_trade record once per ticket id (write=True: live feed only).
    Returns the badge data. Reads the ticket, never changes it."""
    feats = features(b, int(t["t_signal"]), int(t["side"]), float(t["stop_dist"]))
    sc = score(t["strategy"], feats)
    art = load_model()
    out = {"version": art["version"], "archetype": ARCHETYPE.get(t["strategy"]), "features": feats,
           **(sc or {"p_win_logreg": None, "p_win_gbdt": None, "expected_r": None, "note": "log only (calendar flow)"})}
    if write and t["id"] not in _logged(str(_log_path())):
        spread = (quote["ask"] - quote["bid"]) if quote else None
        _append({"kind": "pre_trade", "ticket_id": t["id"], "logged_utc": datetime.now(UTC).isoformat(),
                 "strategy": t["strategy"], "symbol": t["symbol"], "side": t["side"], "t_signal": t["t_signal"],
                 "entry": t["entry"], "stop": t["stop"], "stop_dist": t["stop_dist"], "model0_lots": t.get("lots"),
                 "model0_approved": t.get("approved"), "spread_price": spread,
                 "spread_pips": spread / (10 * point) if spread is not None else None,
                 "bid": quote and quote["bid"], "ask": quote and quote["ask"], **out})
        _logged(str(_log_path())).add(t["id"])
    return out


def attach_outcome(ticket_id: str, net_pnl_r: float, pnl_usd: float | None = None) -> None:
    """Append the realized result of a logged ticket (joined by ticket_id in meta_label_report)."""
    _append({"kind": "outcome", "ticket_id": ticket_id, "net_pnl_r": float(net_pnl_r), "pnl_usd": pnl_usd,
             "logged_utc": datetime.now(UTC).isoformat()})
