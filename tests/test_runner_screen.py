"""Trailing-stop resolver of research/runner_screen.py on a hand-made M1 path."""
import numpy as np

from runner_screen import swap_nights, trail_exits


def path(bids, spread=0.2):
    b = np.array(bids, dtype=np.float64)
    ts = np.arange(len(b), dtype=np.int64) * 60
    return ts, b, b + 0.5, b - 0.5, b + spread, b + 0.5 + spread, b - 0.5 + spread


def test_long_trails_up_and_exits_on_the_raised_stop():
    ts, bo, bh, bl, ao, ah, al = path([100, 101, 103, 105, 104, 102, 101, 99])
    e, x, t1, why = trail_exits(np.array([0]), np.array([1]), np.array([2.0]), np.array([2.0]), np.array([10**9]),
                                ts, bo, bh, bl, ao, ah, al)
    # entry ask 100.2; best bid high 105.5 after bar 3 -> stop 103.5; bar 4 low 103.5 touches it
    assert e[0] == 100.2 and why[0] == 1 and x[0] == 103.5 and t1[0] == 5 * 60


def test_short_gap_through_stop_fills_at_open_and_deadline_closes():
    ts, bo, bh, bl, ao, ah, al = path([100, 100, 103, 100])
    _, x, _, why = trail_exits(np.array([0]), np.array([-1]), np.array([2.0]), np.array([2.0]), np.array([10**9]),
                               ts, bo, bh, bl, ao, ah, al)
    assert why[0] == 1 and x[0] == ao[2]                       # opened above the 102.0 stop: filled at the open
    _, x, t1, why = trail_exits(np.array([0]), np.array([1]), np.array([5.0]), np.array([5.0]), np.array([120]),
                                ts, bo, bh, bl, ao, ah, al)
    assert why[0] == 0 and t1[0] == 120 and x[0] == bo[2]       # deadline: out at the bid open


def test_swap_nights_triple_wednesday():
    from datetime import UTC, datetime
    mon = int(datetime(2024, 1, 8, 15, tzinfo=UTC).timestamp())   # Monday 10:00 New York
    fri = int(datetime(2024, 1, 12, 21, 40, tzinfo=UTC).timestamp())
    assert swap_nights(np.array([mon]), np.array([mon + 3600]))[0] == 0
    assert swap_nights(np.array([mon]), np.array([fri]))[0] == 6   # Mon, Tue, Wed x3, Thu nights
