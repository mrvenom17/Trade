"""Stage A triggers on closed bars (5M or 15M). Pure: arrays in, sides / prices out.

displacement           body > k·ATR14 → trade in the body's direction at the next M1 open.
displacement_pullback  same signal, but a limit order at the body's `frac` retrace (0.5 = midpoint),
                       live for the next N M1 bars; unfilled signals are dropped.
vwap_fade              a displacement bar whose close is more than z_min ATR from session VWAP on the
                       same side as the body → trade against it, back toward VWAP.
asian_sweep            liquidity sweep reversal: a bar after the Asian range (00:00–07:00 UTC) whose high
                       breaks the Asian high but closes back below it → short (mirror at the low → long).
                       First sweep per side per day.
session_orb            opening-range breakout: the high/low of the first `orb_minutes` of each session
                       window (London 08:00, NY 13:00 London time) → the first later bar of that window
                       to close outside the range, in that direction. One signal per range.
Every trigger also needs the bar to close inside a session window and outside the rollover
blackout (`tradable`). The live engine (Phase 3) turns a non-zero side on the latest bar into an
OrderIntent.
"""
from datetime import UTC, datetime

import numpy as np

from msle.config import Session
from msle.sessions import in_rollover, in_session

TRIGGERS = ("displacement", "displacement_pullback", "vwap_fade", "asian_sweep", "session_orb")


def sides(o, c, atr, k: float = 1.5) -> np.ndarray:
    body = np.asarray(c, dtype=np.float64) - np.asarray(o, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(atr) & (np.abs(body) > k * atr), np.sign(body), 0).astype(np.int8)


def fade_sides(o, c, atr, vwap_z, k: float = 1.5, z_min: float = 1.5) -> np.ndarray:
    s = sides(o, c, atr, k)
    z = np.asarray(vwap_z, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        stretched = np.isfinite(z) & (np.abs(z) > z_min) & (np.sign(z) == s)
    return np.where(stretched, -s, 0).astype(np.int8)


def pullback_price(o, c, frac: float = 0.5) -> np.ndarray:
    """Limit price that retraces `frac` of the signal bar's body from its close."""
    o, c = np.asarray(o, dtype=np.float64), np.asarray(c, dtype=np.float64)
    return c - frac * (c - o)


def _local(ts, tz) -> tuple[np.ndarray, np.ndarray]:
    """(local day number, local minute of day) for epoch seconds; offsets looked up per hour."""
    ts = np.asarray(ts, dtype=np.int64)
    hours, inv = np.unique(ts // 3600, return_inverse=True)
    off = np.array([datetime.fromtimestamp(int(h) * 3600, UTC).astimezone(tz).utcoffset().total_seconds()
                    for h in hours], dtype=np.int64)[inv]
    loc = ts + off
    return loc // 86400, (loc % 86400) // 60


def _range_hi_lo(key, h, l, in_range, n_keys):
    hi, lo = np.full(n_keys, -np.inf), np.full(n_keys, np.inf)
    np.maximum.at(hi, key[in_range], h[in_range])
    np.minimum.at(lo, key[in_range], l[in_range])
    return hi, lo


def asian_sweep_sides(ts, h, l, c, tf_min: int, asian_end_min: int = 420):
    """(side, key): sweep reversals of the UTC-day Asian range [00:00, asian_end); key = day*2 + (side>0)
    for one signal per side per day after the session filter."""
    ts, h, l, c = (np.asarray(x) for x in (ts, h, l, c))
    day, minute = (ts // 86400).astype(np.int64), (ts % 86400) // 60
    d = day - day.min()
    hi, lo = _range_hi_lo(d, h, l, minute + tf_min <= asian_end_min, int(d.max()) + 1)
    after = minute >= asian_end_min
    short = after & (h > hi[d]) & (c < hi[d])
    long = after & (l < lo[d]) & (c > lo[d])
    side = np.where(short & ~long, -1, np.where(long & ~short, 1, 0)).astype(np.int8)
    return side, d * 2 + (side > 0)


def orb_sides(ts, h, l, c, tf_min: int, s: Session, orb_minutes: int = 30):
    """(side, key): first close outside each session window's opening range; key = day*n_windows + window."""
    if orb_minutes % tf_min:
        raise ValueError(f"orb_minutes {orb_minutes} must be a multiple of the bar size {tf_min}")
    h, l, c = (np.asarray(x, dtype=np.float64) for x in (h, l, c))
    day, minute = _local(ts, s.tz)
    d = day - day.min()
    nw = len(s.windows)
    side, key = np.zeros(len(c), dtype=np.int8), np.full(len(c), -1, dtype=np.int64)
    for w, (a, b) in enumerate(s.windows):
        ws, we = a.hour * 60 + a.minute, b.hour * 60 + b.minute
        k = d * nw + w
        hi, lo = _range_hi_lo(k, h, l, (minute >= ws) & (minute < ws + orb_minutes), int(k.max()) + 1)
        later = (minute >= ws + orb_minutes) & (minute + tf_min <= we)
        side = np.where(later & (c > hi[k]), 1, np.where(later & (c < lo[k]), -1, side)).astype(np.int8)
        key = np.where(later, k, key)
    return side, key


def first_per_key(idx, key) -> np.ndarray:
    """The earliest of `idx` (sorted bar indices) for each distinct key."""
    _, first = np.unique(key[idx], return_index=True)
    return idx[np.sort(first)]


def tradable(close_ts, s: Session) -> np.ndarray:
    """Session filter at each bar's close (epoch seconds)."""
    out = np.zeros(len(close_ts), dtype=bool)
    for i, t in enumerate(close_ts):
        now = datetime.fromtimestamp(int(t), UTC)
        out[i] = in_session(now, s) and not in_rollover(now, s)
    return out
