"""
tests/day9/test_broker_tokens.py
Day 9: Unit tests for broker_init.InstrumentMaster.get_atm_tokens().
Uses dry_run=True (mock instrument master) — no network calls.
"""
import sys
import os
from datetime import date, timedelta

import pytest

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from broker_init import (  # noqa: E402
    InstrumentMaster,
    BrokerTokens,
    NIFTY_STRIKE_INTERVAL,
    BANKNIFTY_STRIKE_INTERVAL,
)


@pytest.fixture(scope="module")
def master() -> InstrumentMaster:
    im = InstrumentMaster()
    im.load(dry_run=True)
    return im


def _next_thursday(from_date: date | None = None) -> date:
    d = from_date or date.today()
    days_ahead = (3 - d.weekday()) % 7 or 7
    return d + timedelta(days=days_ahead)


# ── ATM Rounding ───────────────────────────────────────────────────────────────

class TestATMRounding:

    def test_nifty_atm_exact_multiple(self, master):
        expiry = master.nearest_weekly_expiry()
        tokens = master.get_atm_tokens(22500.0, expiry, "CE", "NIFTY")
        assert "22500" in tokens.breeze_symbol, \
            f"Expected 22500 in breeze_symbol, got: {tokens.breeze_symbol}"

    def test_nifty_atm_rounds_up(self, master):
        expiry = master.nearest_weekly_expiry()
        # 22476 → nearest 50 = 22500
        tokens = master.get_atm_tokens(22476.0, expiry, "CE", "NIFTY")
        assert "22500" in tokens.breeze_symbol

    def test_nifty_atm_rounds_down(self, master):
        expiry = master.nearest_weekly_expiry()
        # 22524 → nearest 50 = 22500
        tokens = master.get_atm_tokens(22524.0, expiry, "CE", "NIFTY")
        assert "22500" in tokens.breeze_symbol

    def test_banknifty_atm_interval(self, master):
        expiry = master.nearest_weekly_expiry()
        # 48150 → nearest 100 = 48200
        tokens = master.get_atm_tokens(48150.0, expiry, "CE", "BANKNIFTY")
        assert "48200" in tokens.breeze_symbol

    def test_banknifty_atm_rounds_down(self, master):
        expiry = master.nearest_weekly_expiry()
        # 48149 → nearest 100 = 48100
        tokens = master.get_atm_tokens(48149.0, expiry, "CE", "BANKNIFTY")
        assert "48100" in tokens.breeze_symbol


# ── Breeze Symbol Format ───────────────────────────────────────────────────────

class TestBreezeSym:

    def test_ce_format(self, master):
        expiry = master.nearest_weekly_expiry()
        tokens = master.get_atm_tokens(22500.0, expiry, "CE", "NIFTY")
        parts = tokens.breeze_symbol.split("|")
        assert len(parts) == 4, f"Expected 4 pipe-delimited parts: {tokens.breeze_symbol}"
        assert parts[0] == "NIFTY"
        assert parts[3] == "CE"

    def test_pe_format(self, master):
        expiry = master.nearest_weekly_expiry()
        tokens = master.get_atm_tokens(22500.0, expiry, "PE", "NIFTY")
        assert tokens.breeze_symbol.endswith("|PE")

    def test_case_insensitive_opt_type(self, master):
        expiry = master.nearest_weekly_expiry()
        t1 = master.get_atm_tokens(22500.0, expiry, "ce", "nifty")
        t2 = master.get_atm_tokens(22500.0, expiry, "CE", "NIFTY")
        assert t1.breeze_symbol == t2.breeze_symbol
        assert t1.zerodha_instrument_token == t2.zerodha_instrument_token


# ── Zerodha Token ─────────────────────────────────────────────────────────────

class TestZerodhaToken:

    def test_token_is_positive_int(self, master):
        expiry = master.nearest_weekly_expiry()
        tokens = master.get_atm_tokens(22500.0, expiry, "CE", "NIFTY")
        assert isinstance(tokens.zerodha_instrument_token, int)
        assert tokens.zerodha_instrument_token > 0

    def test_ce_pe_different_tokens(self, master):
        expiry = master.nearest_weekly_expiry()
        c = master.get_atm_tokens(22500.0, expiry, "CE", "NIFTY")
        p = master.get_atm_tokens(22500.0, expiry, "PE", "NIFTY")
        assert c.zerodha_instrument_token != p.zerodha_instrument_token

    def test_different_strikes_different_tokens(self, master):
        expiry = master.nearest_weekly_expiry()
        t1 = master.get_atm_tokens(22000.0, expiry, "CE", "NIFTY")
        t2 = master.get_atm_tokens(22050.0, expiry, "CE", "NIFTY")
        assert t1.zerodha_instrument_token != t2.zerodha_instrument_token


# ── Error Handling ─────────────────────────────────────────────────────────────

class TestErrorHandling:

    def test_unloaded_master_raises(self):
        im = InstrumentMaster()
        with pytest.raises(RuntimeError, match="load\\(\\)"):
            im.get_atm_tokens(22500.0, date.today(), "CE", "NIFTY")

    def test_unknown_expiry_raises(self, master):
        """An expiry date outside the mock dataset should raise KeyError."""
        very_old = date(2023, 1, 5)  # guarantees not in mock data
        with pytest.raises(KeyError):
            master.get_atm_tokens(22500.0, very_old, "CE", "NIFTY")

    def test_out_of_range_strike_raises(self, master):
        """Strike < mock range (21000) should raise KeyError."""
        expiry = master.nearest_weekly_expiry()
        with pytest.raises(KeyError):
            master.get_atm_tokens(18000.0, expiry, "CE", "NIFTY")


# ── Nearest Weekly Expiry ─────────────────────────────────────────────────────

class TestNearestWeeklyExpiry:

    def test_returns_thursday(self, master):
        expiry = master.nearest_weekly_expiry()
        assert expiry.weekday() == 3, f"Expected Thursday (3), got {expiry.weekday()}"

    def test_always_future(self, master):
        assert master.nearest_weekly_expiry() > date.today()
