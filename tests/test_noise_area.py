from datetime import UTC, date, datetime, timedelta

import numpy as np

from msle.config import CONFIG_DIR, load_session
from msle.sessions import flat_required, in_session
from msle.strategies.noise_area import DECISIONS, NY, Params, levels, nyse_closed, positions, session_grid, trades


def m1(days, close_of, open_of):
    """M1 bars for NY-local dates: 04:00-09:29 pre-market at an absurd price (must be ignored), then 09:30-16:15."""
    ts, o, c = [], [], []
    for i, d in enumerate(days):
        for minute in range(4 * 60, 16 * 60 + 15):
            ts.append(int(datetime(d.year, d.month, d.day, minute // 60, minute % 60, tzinfo=NY).timestamp()))
            if minute < 570:
                o.append(1e6), c.append(1e6)
            else:
                k = minute - 570
                c.append(close_of(i, k))
                o.append(open_of(i) if k == 0 else c[-2])
    o, c = np.array(o), np.array(c)
    return {"ts": np.array(ts), "o": o, "h": np.maximum(o, c), "l": np.minimum(o, c), "c": c, "volume": np.ones(len(c))}


def bdays(start, n):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def test_open_column_is_0930_new_york_across_dst_and_ignores_premarket():
    days = [date(2024, 1, 17), date(2024, 3, 20), date(2024, 7, 17)]
    g = session_grid(m1(days, lambda i, k: 100.0 + i + 0.01 * k, lambda i: 100.0 + i))
    assert g["date"] == days
    assert np.allclose(g["o"][:, 0], [100.0, 101.0, 102.0])          # never the 1e6 pre-market price
    assert g["c"].max() < 1e3
    utc_open = [datetime.combine(d, datetime.min.time(), NY).replace(hour=9, minute=30).astimezone(UTC).hour * 60 + 30
                for d in days]
    assert utc_open == [14 * 60 + 30, 13 * 60 + 30, 13 * 60 + 30]       # 20 Mar: US already on EDT


def test_sigma_is_the_mean_of_the_previous_14_sessions_only():
    days = bdays(date(2024, 4, 1), 18)                                   # no NYSE holiday in this span
    rng = np.random.default_rng(1)
    drift = rng.normal(0, 0.001, size=(18, 391))
    g = session_grid(m1(days, lambda i, k: 100 * (1 + drift[i, : k + 1].sum()), lambda i: 100.0))
    p = Params()
    lv = levels(g, p)
    col = (DECISIONS[0] - 570) - 1                                       # bar 09:59 ends at 10:00
    move = np.abs(g["c"][:, col] / g["o"][:, 0] - 1)
    assert np.isnan(lv["sigma"][13, 0])
    assert np.isclose(lv["sigma"][15, 0], move[1:15].mean())
    drift[15] *= 5                                                       # day 15 changes: its own sigma must not
    g2 = session_grid(m1(days, lambda i, k: 100 * (1 + drift[i, : k + 1].sum()), lambda i: 100.0))
    lv2 = levels(g2, p)
    assert np.allclose(lv2["sigma"][:16], lv["sigma"][:16], equal_nan=True)
    assert not np.allclose(lv2["sigma"][16], lv["sigma"][16])


def test_bands_are_gap_adjusted():
    days = bdays(date(2024, 4, 1), 17)
    opens = [100.0] * 16 + [103.0]                                       # last day gaps up over a 100-ish close
    g = session_grid(m1(days, lambda i, k: opens[i] * (1 + 0.0001 * np.sin(k)), lambda i: opens[i]))
    lv = levels(g, Params())
    s, prev = lv["sigma"][16], g["c"][15, -2]
    assert np.allclose(lv["upper"][16], 103.0 * (1 + s))
    assert np.allclose(lv["lower"][16], prev * (1 - s))                  # min(open, prev close)


def lv_of(price, upper, lower, vwap):
    f = lambda x: np.array([x], dtype=float)                             # noqa: E731
    return {"price": f(price), "upper": f(upper), "lower": f(lower), "vwap": f(vwap)}


def test_entries_trailing_exit_long_only_and_1600_flatten():
    n = len(DECISIONS)
    up, lo, vw = [101.0] * n, [99.0] * n, [100.0] * n
    px = [100, 102, 103, 102, 100.5, 100, 100, 100, 98, 98, 98, 98]      # long 10:30, exits 12:00, short 14:00
    lv = lv_of(px, up, lo, vw)
    t = trades(positions(lv, Params()))
    assert t.tolist() == [[0, 1, 4, 1], [0, 8, n, -1]]                   # the short is flattened at 16:00 (j = n)
    assert trades(positions(lv, Params(long_only=True))).tolist() == [[0, 1, 4, 1]]
    lv = lv_of(px, up, lo, [102.5] * n)                                  # VWAP above Upper
    assert trades(positions(lv, Params(vwap_entry=True))).tolist()[0][:2] == [0, 2]
    # 11:00 at 102 < max(Upper, VWAP) = 102.5 exits; pure band re-enters at once (102 > Upper): held, no round trip
    assert positions(lv, Params())[0, 1:4].tolist() == [1, 1, 1]
    assert positions(lv, Params(vwap_entry=True))[0, 1:4].tolist() == [0, 1, 0]


def test_nas100_session_config_flattens_at_1600_new_york():
    s = load_session(CONFIG_DIR / "session_nas100.json")
    w, su = datetime(2024, 1, 17, tzinfo=UTC), datetime(2024, 7, 17, tzinfo=UTC)
    assert not flat_required(w.replace(hour=20, minute=59), s) and flat_required(w.replace(hour=21), s)
    assert not flat_required(su.replace(hour=19, minute=59), s) and flat_required(su.replace(hour=20), s)
    assert in_session(w.replace(hour=14, minute=30), s) and not in_session(w.replace(hour=14, minute=29), s)


def test_nyse_holidays_and_early_closes():
    hol, early = nyse_closed(2020, 2024)
    assert {date(2020, 1, 20), date(2020, 7, 3), date(2021, 12, 24), date(2022, 6, 20), date(2024, 3, 29)} <= hol
    assert {date(2020, 11, 27), date(2023, 7, 3), date(2024, 12, 24)} <= early
    assert date(2020, 7, 3) not in early and date(2021, 6, 18) not in hol      # Juneteenth starts in 2022


def test_live_adapter_emits_entry_only_at_a_decision_mark():
    from msle.strategies.noise_area import NoiseArea
    days = bdays(date(2024, 4, 1), 17)
    up = lambda i, k: 100 * (1 + (0.02 * k / 30 if i == 16 else 0.0005 * np.sin(k + i)))   # noqa: E731
    b = m1(days, up, lambda i: 100.0)
    end = int(datetime(2024, 4, 23, 10, 0, tzinfo=NY).timestamp())                    # day 16 = 2024-04-23
    cut = {k: v[b["ts"] < end] for k, v in b.items()}
    now = datetime.fromtimestamp(end, UTC)
    s = NoiseArea(tf=1)
    it = s.on_bar(cut, now)
    assert it is not None and it.side == 1 and it.sl_distance > 0 and s.target(cut, now) == 1
    early = {k: v[b["ts"] < end - 60] for k, v in b.items()}                          # bar ends 09:59: no decision
    assert s.on_bar(early, now) is None
    assert s.on_bar(cut, now) is None                                                 # already long: no new intent
