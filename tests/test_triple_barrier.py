from datetime import UTC, datetime

import numpy as np
import pytest

from msle.config import load_session
from triple_barrier import SL, TP, VERTICAL, label

CFG = {"sl_atr": 1.5, "tp_atr": 2.25, "max_hold_min": 60, "commission_per_lot": 7.0, "contract_size": 100}
T0 = int(datetime(2027, 1, 13, 9, 0, tzinfo=UTC).timestamp())
SPREAD = 0.2
COMM_R = 0.07 / 1.5


def m1(bid_rows, t0=T0):
    """bid_rows: [(o, h, l, c)]; ask = bid + SPREAD."""
    b = np.array(bid_rows, dtype=np.float64)
    out = {"ts": t0 + 60 * np.arange(len(b), dtype=np.int64)}
    for i, f in enumerate("ohlc"):
        out[f"bid_{f}"] = b[:, i]
        out[f"ask_{f}"] = b[:, i] + SPREAD
    return out


def one(rows, side=1, t0=T0):
    r = label([t0], [side], [1.0], m1(rows, t0), CFG, load_session())
    return {k: v[0] for k, v in r.items()}


FLAT = (100.0, 100.1, 99.9, 100.0)


def test_buy_tp_first():                    # entry ask 100.2: SL 98.7, TP 102.45
    r = one([FLAT, (100.0, 102.5, 99.5, 102.4)])
    assert (r["reason"], r["y"], r["exit"]) == (TP, 1, pytest.approx(102.45))
    assert r["r_net"] == pytest.approx(1.5 - COMM_R)


def test_buy_sl_first():
    r = one([FLAT, (100.0, 100.5, 98.6, 99.0), (99.0, 103.0, 99.0, 103.0)])
    assert (r["reason"], r["y"], r["exit"]) == (SL, 0, pytest.approx(98.7))
    assert r["r_net"] == pytest.approx(-1.0 - COMM_R)


def test_both_in_one_bar_counts_as_stop():
    r = one([FLAT, (100.0, 103.0, 98.0, 101.0)])
    assert r["reason"] == SL and r["y"] == 0


def test_gap_through_stop_fills_at_open():
    r = one([FLAT, (97.0, 97.5, 96.5, 97.2)])
    assert r["reason"] == SL and r["exit"] == pytest.approx(97.0)
    assert r["r_net"] < -2


def test_vertical_barrier_exits_at_open_after_max_hold():
    r = one([FLAT] * 59 + [(100.5, 100.6, 100.4, 100.5), (100.6, 100.7, 100.5, 100.6)])
    assert (r["reason"], r["y"], r["exit"]) == (VERTICAL, 0, pytest.approx(100.6))
    assert r["t1"] == T0 + 3600


def test_sell_mirror_pays_spread():           # entry bid 100.0: SL ask 101.5, TP ask 97.75
    r = one([FLAT, (99.0, 99.2, 97.5, 97.6)], side=-1)
    assert (r["reason"], r["y"], r["exit"]) == (TP, 1, pytest.approx(97.75))
    r = one([FLAT, (100.0, 101.35, 99.9, 101.0)], side=-1)           # ask high 101.55 >= 101.5
    assert r["reason"] == SL and r["exit"] == pytest.approx(101.5)


def test_deadline_capped_at_hard_flatten():
    t0 = int(datetime(2027, 1, 13, 20, 0, tzinfo=UTC).timestamp())   # flatten 20:30 UTC
    r = one([FLAT] * 40, t0=t0)
    assert r["reason"] == VERTICAL and r["t1"] == t0 + 1800
