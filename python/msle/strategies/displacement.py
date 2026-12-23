"""Stage A: ATR-displacement trigger on closed 5M bars.

A bar whose body exceeds k·ATR14 signals a trade in the body's direction, if the bar closes inside
a session window and outside the rollover blackout. Pure: arrays in, sides out. The live engine
(Phase 3) turns a non-zero side on the latest bar into an OrderIntent.
"""
from datetime import UTC, datetime

import numpy as np

from msle.config import Session
from msle.sessions import in_rollover, in_session


def sides(o, c, atr, k: float = 1.5) -> np.ndarray:
    body = np.asarray(c, dtype=np.float64) - np.asarray(o, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(atr) & (np.abs(body) > k * atr), np.sign(body), 0).astype(np.int8)


def tradable(close_ts, s: Session) -> np.ndarray:
    """Session filter at each bar's close (epoch seconds)."""
    out = np.zeros(len(close_ts), dtype=bool)
    for i, t in enumerate(close_ts):
        now = datetime.fromtimestamp(int(t), UTC)
        out[i] = in_session(now, s) and not in_rollover(now, s)
    return out
