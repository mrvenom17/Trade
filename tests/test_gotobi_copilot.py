"""Gotobi + #7 in the co-pilot: Tokyo holiday rolling (Dec 31 - Jan 3, 2027 table), the hard 20-pip stop,
the max_spread_pips filter at the 09:55 JST bar, and USDJPY lots sized in USD (P&L is in JPY)."""
from datetime import UTC, date, datetime

import numpy as np
import pytest

from msle import copilot as cp
from msle.strategies import atr_rules
from msle.strategies.gotobi import COVERED, gotobi_dates, gotobi_day, tokyo_business

P = cp.AccountProfile()


def test_tokyo_bank_holidays_and_rolling():
    for d in (date(2024, 12, 31), date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3), date(2026, 12, 31)):
        assert not tokyo_business(d)
    g = set(gotobi_dates(2024, 2027))
    assert date(2024, 12, 30) in g                  # Jan 5 2025 (Sun) -> 4 Sat, 3/2 bank, 1 holiday, Dec 31 bank -> Mon 30
    assert date(2025, 1, 6) not in g and date(2025, 1, 10) in g
    assert date(2026, 1, 5) in g                    # Mon Jan 5 2026 is an ordinary business day
    assert date(2026, 12, 30) in g                  # Dec 31 2026 is the month-end and a bank holiday -> Wed 30
    assert date(2027, 3, 19) in g                   # 20th Sat -> Fri 19 (Mon Mar 22 substitute for the equinox)
    assert date(2027, 4, 30) in g                   # May 5 (holiday) -> 4, 3 holidays -> 2 Sun, 1 Sat -> Fri Apr 30
    assert date(2027, 9, 20) not in g and date(2027, 9, 17) in g    # 20th = Respect for the Aged Day -> Fri 17
    assert all(tokyo_business(d) for d in g)
    assert gotobi_day(date(2027, 4, 30)) and not gotobi_day(date(2027, 5, 6))


def test_years_outside_the_holiday_table_refuse_instead_of_guessing():
    with pytest.raises(ValueError, match="holiday table"):
        gotobi_day(date(COVERED.stop, 1, 5))
    with pytest.raises(ValueError, match="holiday table"):
        gotobi_day(date(COVERED.stop - 1, 12, 28))   # its Gotobi roll could come back from next January


def bars(t0, n, bid, spread=0.004):
    ts = t0 + np.arange(n, dtype=np.int64) * 60
    b = {"ts": ts, "volume": np.ones(n)}
    for x in "ohlc":
        b[f"bid_{x}"] = np.full(n, bid)
        b[f"ask_{x}"] = b[f"bid_{x}"] + spread
    return b


GP = cp.load_strategies().strategies["gotobi_postfix_short"]


def test_gotobi_sells_the_0955_jst_bar_with_a_hard_20_pip_stop_and_1020_exit():
    t_in = int(datetime(2024, 12, 30, 0, 55, tzinfo=UTC).timestamp())         # 09:55 JST on a Gotobi day
    b = bars(t_in - 3600, 120, 157.30)
    s = atr_rules.signal("gotobi_postfix_short", GP.model_dump(), b, t_in + 30)
    assert (s["t_signal"], s["side"], s["entry"]) == (t_in, -1, 157.30)
    assert s["stop"] == pytest.approx(157.50) and s["stop_dist"] == pytest.approx(0.20)       # 20 pips
    assert s["exit_utc"] == t_in + 25 * 60 and s["act_by_utc"] == t_in + 5 * 60
    assert atr_rules.signal("gotobi_postfix_short", GP.model_dump(), b, t_in - 60) is None     # before the bar
    plain = int(datetime(2024, 12, 27, 0, 55, tzinfo=UTC).timestamp())          # Fri Dec 27: not a Gotobi day
    assert atr_rules.signal("gotobi_postfix_short", GP.model_dump(), bars(plain - 3600, 120, 157.0), plain + 30) is None
    p = {**GP.model_dump(), "max_spread_pips": 9.9}
    assert atr_rules.signal("gotobi_postfix_short", p, b, t_in + 30)["stop_dist"] == pytest.approx(0.20)  # not config


def test_spread_filter_in_pips_and_lots_sized_in_usd():
    t_in = int(datetime(2024, 12, 30, 0, 55, tzinfo=UTC).timestamp())
    s = atr_rules.signal("gotobi_postfix_short", GP.model_dump(), bars(t_in - 3600, 120, 157.30), t_in + 30)
    a = cp.account(P, [], {}, t_in + 30)
    ok = cp.ticket(s, GP, P, a, {"bid": 157.300, "ask": 157.317}, None, [], t_in + 30)     # 1.7 pips
    wide = cp.ticket(s, GP, P, a, {"bid": 157.300, "ask": 157.319}, None, [], t_in + 30)   # 1.9 pips
    spread = lambda t: next(c for c in t["checks"] if c["name"] == "spread")                 # noqa: E731
    assert spread(ok)["ok"] and not spread(wide)["ok"] and not wide["approved"]
    assert spread(ok)["detail"] == "1.7 / 1.8 pips"
    # $2,500 x 0.25% = $6.25; 20 pips x 100,000 = 20,000 JPY a lot = $126.98 at 157.50 -> 0.04 lot = $5.08
    assert ok["lots"] == 0.04 and ok["risk_usd"] == pytest.approx(0.04 * 20_000 / 157.50)
    assert ok["approved"]


def test_jpy_pnl_and_open_risk_are_converted_to_usd():
    assert cp.pnl_usd(-1, 157.30, 157.10, 0.04, 100_000, "USDJPY.pro") == pytest.approx(800 / 157.10)
    assert cp.pnl_usd(1, 1.1000, 1.1010, 1.0, 100_000, "EURUSD") == pytest.approx(100.0)
    assert cp.usd_per_quote("XAUUSD", 2000) == 1.0 and cp.usd_per_quote("USDJPY", 150) == pytest.approx(1 / 150)
    t = datetime(2024, 12, 30, 1, 0, tzinfo=UTC).timestamp()
    fill = {"kind": "copilot_fill", "ts": datetime.fromtimestamp(t, UTC).isoformat(), "ticket_id": "g", "symbol": "USDJPY.pro",
            "side": -1, "lots": 0.04, "entry": 157.30, "stop": 157.50, "contract_size": 100_000.0}
    a = cp.account(P, [fill], {"USDJPY.pro": {"bid": 157.38, "ask": 157.40}}, t)
    assert a["per_asset"]["USDJPY.pro"]["open_risk_usd"] == pytest.approx(0.04 * 20_000 / 157.50)
    assert a["floating"] == pytest.approx(-0.04 * 100_000 * 0.10 / 157.40)


def test_config_schema_needs_et_times_except_for_gotobi_and_a_spread_limit():
    base = {"symbol": "USDJPY.pro", "contract_size": 100000, "point": 0.001, "max_spread_pips": 1.8}
    cp.StrategiesFile.model_validate({"strategies": {"gotobi_postfix_short": base}})
    with pytest.raises(ValueError, match="entry_window_et"):
        cp.StrategiesFile.model_validate({"strategies": {"usdjpy_lon_trend_mom": base}})
    with pytest.raises(ValueError, match="max_spread"):
        cp.StrategyParams.model_validate({k: v for k, v in base.items() if k != "max_spread_pips"})
    assert {"usdjpy_lon_trend_mom", "gotobi_postfix_short"} <= set(cp.LIVE_RULES)


def test_january_2027_gotobi_dates_and_first_live_trigger():
    from datetime import date  # noqa: PLC0415
    from msle.strategies.gotobi import gotobi_dates  # noqa: PLC0415
    assert [d.day for d in gotobi_dates(2027, 2027) if d.month == 1] == [5, 8, 15, 20, 25, 29]   # 10th Sun -> Fri 8th
    assert date(2027, 1, 5).weekday() == 1                          # Tuesday: 00:55 UTC = 09:55 JST = 06:25 IST
