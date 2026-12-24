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


# ---- limit entries (displacement_pullback) ------------------------------------------------
LCFG = {**CFG, "pullback_bars": 6}


def lim(rows, px, side=1):
    r = label([T0], [side], [1.0], m1(rows), LCFG, load_session(), limit_px=[px])
    return {k: v[0] for k, v in r.items()}


def test_buy_limit_fills_at_limit_then_resolves():   # ask low 99.6 <= 99.7: fill 99.7, SL 98.2, TP 101.95
    r = lim([FLAT, (99.5, 99.6, 99.4, 99.5), (99.5, 102.0, 99.5, 101.9)], 99.7)
    assert (r["t_in"], r["entry"], r["reason"], r["exit"]) == (T0 + 60, pytest.approx(99.7), TP, pytest.approx(101.95))


def test_limit_opening_through_fills_at_open():
    r = lim([(99.0, 99.1, 98.9, 99.0)], 99.7)          # ask opens 99.2, below the limit
    assert r["entry"] == pytest.approx(99.2)


def test_fill_bar_checks_only_the_stop():
    tp_in_fill_bar = lim([(99.5, 102.5, 99.4, 99.5), FLAT], 99.7)
    assert tp_in_fill_bar["reason"] != TP              # the high may have come before the fill
    sl_in_fill_bar = lim([(99.5, 99.6, 98.0, 99.5)], 99.7)
    assert (sl_in_fill_bar["reason"], sl_in_fill_bar["exit"]) == (SL, pytest.approx(98.2))


def test_unfilled_limit_is_dropped():
    r = lim([FLAT] * 6 + [(99.0, 99.1, 98.9, 99.0)], 99.0)   # fills only on the 7th bar: too late
    assert r["reason"] == -2 and r["t_in"] == -1


def test_sell_limit_fills_on_the_bid():
    r = lim([FLAT, (100.3, 100.5, 100.2, 100.3)], 100.4, side=-1)
    assert (r["t_in"], r["entry"]) == (T0 + 60, pytest.approx(100.4))
