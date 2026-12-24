"""Stage A triggers on closed bars (5M or 15M). Pure: arrays in, sides / prices out.

displacement           body > k·ATR14 → trade in the body's direction at the next M1 open.
displacement_pullback  same signal, but a limit order at the body's `frac` retrace (0.5 = midpoint),
                       live for the next N M1 bars; unfilled signals are dropped.
vwap_fade              a displacement bar whose close is more than z_min ATR from session VWAP on the
                       same side as the body → trade against it, back toward VWAP.
Every trigger also needs the bar to close inside a session window and outside the rollover
blackout (`tradable`). The live engine (Phase 3) turns a non-zero side on the latest bar into an
OrderIntent.
"""
from datetime import UTC, datetime

import numpy as np

from msle.config import Session
from msle.sessions import in_rollover, in_session

TRIGGERS = ("displacement", "displacement_pullback", "vwap_fade")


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


def tradable(close_ts, s: Session) -> np.ndarray:
    """Session filter at each bar's close (epoch seconds)."""
    out = np.zeros(len(close_ts), dtype=bool)
    for i, t in enumerate(close_ts):
        now = datetime.fromtimestamp(int(t), UTC)
        out[i] = in_session(now, s) and not in_rollover(now, s)
    return out
