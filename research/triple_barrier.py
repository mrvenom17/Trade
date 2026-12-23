"""Triple-barrier labels for primary signals, resolved on M1 bid/ask with live SL/TP geometry.

Entry: the first M1 bar at or after the signal bar's close, at its open (ask for buys, bid for
sells), the price the executor would get right after the bar closes.
Barriers: SL = entry ∓ sl_atr·ATR, TP = entry ± tp_atr·ATR (server-side, like the executor),
vertical = min(entry + max_hold_min, that day's hard flatten).
Within an M1 bar, a gap through a barrier fills at the open, and SL wins when both barriers
are inside the bar (conservative). Buys exit on the bid, sells on the ask, so the spread is
paid. Label 1 means TP was hit first; SL and vertical exits are 0. r_net is in R after commission.
"""
from datetime import UTC, datetime

import numpy as np
from numba import njit

from msle.config import Session
from msle.sessions import at_time

TP, SL, VERTICAL, NO_DATA = 1, -1, 0, -2


@njit(cache=True)
def _resolve(entry_ts, side, sl_d, tp_d, deadline, ts, bo, bh, bl, bc, ao, ah, al, ac):
    n, m = len(entry_ts), len(ts)
    entry = np.full(n, np.nan)
    exit_px = np.full(n, np.nan)
    exit_ts = np.zeros(n, dtype=np.int64)
    reason = np.full(n, NO_DATA, dtype=np.int8)
    for k in range(n):
        j = np.searchsorted(ts, entry_ts[k])
        if j >= m or ts[j] >= deadline[k]:
            continue
        s = side[k]
        e = ao[j] if s > 0 else bo[j]
        sl, tp = e - s * sl_d[k], e + s * tp_d[k]
        entry[k] = e
        while j < m:
            if ts[j] >= deadline[k]:
                exit_px[k], exit_ts[k], reason[k] = (bo[j] if s > 0 else ao[j]), ts[j], VERTICAL
                break
            if s > 0:
                if bo[j] <= sl:
                    exit_px[k], reason[k] = bo[j], SL
                elif bl[j] <= sl:
                    exit_px[k], reason[k] = sl, SL
                elif bo[j] >= tp:
                    exit_px[k], reason[k] = bo[j], TP
                elif bh[j] >= tp:
                    exit_px[k], reason[k] = tp, TP
            else:
                if ao[j] >= sl:
                    exit_px[k], reason[k] = ao[j], SL
                elif ah[j] >= sl:
                    exit_px[k], reason[k] = sl, SL
                elif ao[j] <= tp:
                    exit_px[k], reason[k] = ao[j], TP
                elif al[j] <= tp:
                    exit_px[k], reason[k] = tp, TP
            if reason[k] != NO_DATA:
                exit_ts[k] = ts[j] + 60
                break
            j += 1
        if reason[k] == NO_DATA:                # data ended before any barrier
            exit_px[k], exit_ts[k], reason[k] = (bc[m - 1] if s > 0 else ac[m - 1]), ts[m - 1] + 60, VERTICAL
    return entry, exit_px, exit_ts, reason


def deadlines(entry_ts, max_hold_min: int, s: Session) -> np.ndarray:
    """min(entry + max hold, hard flatten on the entry's date in the flatten timezone)."""
    out = np.empty(len(entry_ts), dtype=np.int64)
    for i, t in enumerate(entry_ts):
        flat = int(at_time(datetime.fromtimestamp(int(t), UTC), s.flatten_tz, s.flatten_time).timestamp())
        out[i] = min(int(t) + max_hold_min * 60, flat if flat > t else int(t))
    return out


def label(entry_ts, side, atr, m1: dict, cfg: dict, s: Session) -> dict:
    entry_ts = np.asarray(entry_ts, dtype=np.int64)
    side = np.asarray(side, dtype=np.int64)
    sl_d = cfg["sl_atr"] * np.asarray(atr, dtype=np.float64)
    tp_d = cfg["tp_atr"] * np.asarray(atr, dtype=np.float64)
    dl = deadlines(entry_ts, cfg["max_hold_min"], s)
    entry, exit_px, exit_ts, reason = _resolve(
        entry_ts, side, sl_d, tp_d, dl, m1["ts"], m1["bid_o"], m1["bid_h"], m1["bid_l"], m1["bid_c"],
        m1["ask_o"], m1["ask_h"], m1["ask_l"], m1["ask_c"])
    comm_r = cfg["commission_per_lot"] / cfg["contract_size"] / sl_d
    r_net = (exit_px - entry) * side / sl_d - comm_r
    return {"entry": entry, "exit": exit_px, "t1": exit_ts, "reason": reason,
            "y": (reason == TP).astype(np.int8), "r_net": r_net, "comm_r": comm_r, "sl_d": sl_d}
