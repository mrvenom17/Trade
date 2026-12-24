"""Stationary bar features, shared by research (all bars at once) and live (a rolling buffer).

Every value at bar t uses only bars <= t (tests/test_features.py checks that) and the live engine
gets identical numbers from the last WARMUP_BARS bars. Bars are numpy arrays of equal length:
  ts      bar open time, epoch seconds (int64)
  o h l c mid prices
  spread  mean ask - bid over the bar
  volume  traded volume; may be 0 on quiet bars
Raw prices never appear in the output: everything is a ratio, an ATR multiple or a cycle.
"""
import math
from datetime import UTC, datetime, time
from zoneinfo import ZoneInfo

import numpy as np

GK_K = 2.0 * math.log(2.0) - 1.0
NY = ZoneInfo("America/New_York")
WARMUP_BARS = 600          # > one 5M trading day (276 bars) + ATR/GK/OB memory; live keeps at least this many
OB_CAP = 10.0              # ATR units; also the value when no unmitigated OB exists

FEATURES = ("side", "body_atr", "efficiency", "gk_vol", "gk_ratio", "spread_atr", "vwap_z",
            "tod_sin", "tod_cos", "ob_bull_d", "ob_bear_d")
# Optional causal context (bar_features(..., context=True)): prior trading day's high/low/close distance in
# bar ATR, bar ATR / 1h ATR, and daily ATR(5) / ATR(20) over the prior days.
CONTEXT = ("d_prev_h", "d_prev_l", "d_prev_c", "atr_bar_1h", "atr_5d_20d")
FEATURES_CTX = FEATURES + CONTEXT
CONTEXT_WARMUP_DAYS = 22   # trading days the live window must span for exact context values (20 + prior + partial first)


def garman_klass(o, h, l, c):
    """Per-bar Garman-Klass variance: 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2 (>= 0)."""
    o, h, l, c = (np.asarray(x, dtype=np.float64) for x in (o, h, l, c))
    return 0.5 * np.log(h / l) ** 2 - GK_K * np.log(c / o) ** 2


def atr(h, l, c, n=14):
    """Wilder ATR, seeded with the mean of the first n true ranges; NaN before that."""
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
    out = np.full(len(c), np.nan)
    if len(c) < n:
        return out
    out[n - 1] = tr[:n].mean()
    for i in range(n, len(c)):
        out[i] = out[i - 1] + (tr[i] - out[i - 1]) / n
    return out


def rolling_mean(x, n):
    cs = np.cumsum(np.r_[0.0, x])
    out = np.full(len(x), np.nan)
    out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def trading_day_ids(ts, tz: ZoneInfo = NY, reset: time = time(17)) -> np.ndarray:
    """Integer id of the trading day each bar belongs to (day starts at `reset` in `tz`)."""
    ts = np.asarray(ts, dtype=np.int64)
    hours, inv = np.unique(ts // 3600, return_inverse=True)        # DST changes on the hour
    off = np.array([datetime.fromtimestamp(int(hh) * 3600, UTC).astimezone(tz).utcoffset().total_seconds()
                    for hh in hours], dtype=np.int64)
    return (ts + off[inv] - (reset.hour * 3600 + reset.minute * 60)) // 86400


def _group_cumsum(x, day):
    cs = np.cumsum(x)
    start = np.r_[True, day[1:] != day[:-1]]
    return cs - (cs - x)[start][np.cumsum(start) - 1]


def session_vwap(h, l, c, volume, day):
    """Volume-weighted typical price since the trading-day reset. Where the day's cumulative
    volume is still 0, falls back to the equal-weight mean of typical price: never divides by 0."""
    tp = (h + l + c) / 3.0
    v = np.where(np.isfinite(volume) & (volume > 0), volume, 0.0)
    cv, cpv = _group_cumsum(v, day), _group_cumsum(tp * v, day)
    ctp, cnt = _group_cumsum(tp, day), _group_cumsum(np.ones_like(tp), day)
    return np.where(cv > 0, cpv / np.where(cv > 0, cv, 1.0), ctp / cnt)


def ob_distances(o, h, l, c, a, k=1.5, lookback=10, max_age=288):
    """Distance of the close to the nearest unmitigated bullish / bearish Order Block, in ATR.

    Bullish OB: bar j has body > k·ATR (displacement) and bar j+1 leaves a Fair Value Gap
    (low[j+1] > high[j-1]); the zone is the last bearish candle in the `lookback` bars before j.
    It is known at bar j+1's close, and is retired when price trades back into it
    (low <= zone high) or after `max_age` bars. Bearish is the mirror image. Clipped to ±OB_CAP;
    +OB_CAP (bull) / -OB_CAP (bear) when none is active.
    """
    n = len(c)
    bull_d, bear_d = np.full(n, OB_CAP), np.full(n, -OB_CAP)
    bulls, bears = [], []                                   # (born, lo, hi)
    for t in range(n):
        j = t - 1
        if j >= 1 and np.isfinite(a[j]):
            body = c[j] - o[j]
            if body > k * a[j] and l[t] > h[j - 1]:
                i = next((i for i in range(j - 1, max(j - 1 - lookback, -1), -1) if c[i] < o[i]), None)
                if i is not None:
                    bulls.append((t, l[i], h[i]))
            elif body < -k * a[j] and h[t] < l[j - 1]:
                i = next((i for i in range(j - 1, max(j - 1 - lookback, -1), -1) if c[i] > o[i]), None)
                if i is not None:
                    bears.append((t, l[i], h[i]))
        bulls = [z for z in bulls if t - z[0] <= max_age and l[t] > z[2]]
        bears = [z for z in bears if t - z[0] <= max_age and h[t] < z[1]]
        if np.isfinite(a[t]) and a[t] > 0:
            if bulls:
                mid = min((0.5 * (lo + hi) for _, lo, hi in bulls), key=lambda m: abs(c[t] - m))
                bull_d[t] = np.clip((c[t] - mid) / a[t], -OB_CAP, OB_CAP)
            if bears:
                mid = min((0.5 * (lo + hi) for _, lo, hi in bears), key=lambda m: abs(c[t] - m))
                bear_d[t] = np.clip((c[t] - mid) / a[t], -OB_CAP, OB_CAP)
    return bull_d, bear_d


def _lag_mean(x, n):
    """Mean of x over the n entries before each index (NaN until there are n)."""
    return np.r_[np.nan, rolling_mean(x, n)[:-1]] if len(x) else x


def daily_context(ts, h, l, c) -> dict:
    """Per-bar values from completed trading days (17:00 New York reset) before the bar's day:
    prev_h / prev_l / prev_c, atr5d / atr20d (simple means of daily true range over the prior 5 / 20 days),
    trend_eff = |C[D-1] - C[D-6]| / sum |C[i] - C[i-1]|, i = D-5..D-1, and `day` (trading day id)."""
    day = trading_day_ids(ts)
    _, start, inv = np.unique(day, return_index=True, return_inverse=True)
    dh, dl = np.maximum.reduceat(h, start), np.minimum.reduceat(l, start)
    dc = c[np.r_[start[1:], len(c)] - 1]
    pc = np.r_[np.nan, dc[:-1]]
    tr = np.where(np.isnan(pc), dh - dl, np.maximum(dh - dl, np.maximum(np.abs(dh - pc), np.abs(dl - pc))))
    absdiff = np.abs(np.diff(dc, prepend=dc[0]))            # day 0 never falls inside a window used below
    num = np.r_[np.full(6, np.nan), np.abs(dc[5:-1] - dc[:-6])][: len(dc)]
    with np.errstate(invalid="ignore", divide="ignore"):
        per_day = {"prev_h": np.r_[np.nan, dh[:-1]], "prev_l": np.r_[np.nan, dl[:-1]], "prev_c": pc,
                   "atr5d": _lag_mean(tr, 5), "atr20d": _lag_mean(tr, 20), "trend_eff": num / (_lag_mean(absdiff, 5) * 5)}
    return {"day": day, **{k: v[inv] for k, v in per_day.items()}}


def hourly_atr(ts, h, l, c, tf_min: int, n: int = 14) -> np.ndarray:
    """Wilder ATR(n) of 1h bars built from these bars, as of each bar's close: the last hour that has
    closed by then (the bar's own hour only when the bar ends on the hour)."""
    ts = np.asarray(ts, dtype=np.int64)
    hour = ts // 3600
    _, start, inv = np.unique(hour, return_index=True, return_inverse=True)
    a1 = atr(np.maximum.reduceat(h, start), np.minimum.reduceat(l, start), c[np.r_[start[1:], len(c)] - 1], n)
    k = inv - ((ts + tf_min * 60) % 3600 != 0)               # previous hour unless this bar closes it
    return np.where(k >= 0, a1[np.maximum(k, 0)], np.nan)


def bar_features(b: dict, tf_min: int = 5, atr_n: int = 14, ob_k: float = 1.5, context: bool = False) -> dict:
    """All per-bar features (every FEATURES name except `side`, plus CONTEXT if `context`), `atr`, and with
    context also `trend_eff`. NaN during warm-up."""
    o, h, l, c = (np.asarray(b[x], dtype=np.float64) for x in "ohlc")
    a = atr(h, l, c, atr_n)
    gk = garman_klass(o, h, l, c)
    gk20, gk100 = np.sqrt(rolling_mean(gk, 20)), np.sqrt(rolling_mean(gk, 100))
    day = trading_day_ids(b["ts"])
    close_min = ((np.asarray(b["ts"], dtype=np.int64) + tf_min * 60) % 86400) / 60.0
    with np.errstate(invalid="ignore", divide="ignore"):
        f = {
            "atr": a,
            "body_atr": (c - o) / a,
            "efficiency": np.abs(c - o) / np.maximum(h - l, 1e-9),
            "gk_vol": gk20,
            "gk_ratio": gk20 / gk100,
            "spread_atr": np.asarray(b["spread"], dtype=np.float64) / a,
            "vwap_z": (c - session_vwap(h, l, c, np.asarray(b["volume"], dtype=np.float64), day)) / a,
            "tod_sin": np.sin(2 * np.pi * close_min / 1440.0),
            "tod_cos": np.cos(2 * np.pi * close_min / 1440.0),
        }
    f["ob_bull_d"], f["ob_bear_d"] = ob_distances(o, h, l, c, a, ob_k)
    if context:
        d = daily_context(b["ts"], h, l, c)
        with np.errstate(invalid="ignore", divide="ignore"):
            f.update(d_prev_h=(c - d["prev_h"]) / a, d_prev_l=(c - d["prev_l"]) / a, d_prev_c=(c - d["prev_c"]) / a,
                     atr_bar_1h=a / hourly_atr(b["ts"], h, l, c, tf_min, atr_n), atr_5d_20d=d["atr5d"] / d["atr20d"],
                     trend_eff=d["trend_eff"])
    return f


def vectors(f: dict, idx, side, names=FEATURES) -> np.ndarray:
    """Model input rows in `names` order (FEATURES or FEATURES_CTX) for bar indices `idx`, trade direction `side`."""
    idx = np.asarray(idx)
    cols = [np.broadcast_to(np.asarray(side, dtype=np.float64), idx.shape)] + [f[k][idx] for k in names[1:]]
    return np.column_stack(cols).astype(np.float32)
