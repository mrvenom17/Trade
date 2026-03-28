"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 9: Morning Ritual — Broker Auth & Token Resolution
═══════════════════════════════════════════════════════════════════════════════
Run once at 08:30 IST before starting engine.py.

Usage:
    python3 broker_init.py [--dry-run]

Environment variables required:
    BREEZE_API_KEY          ICICI Breeze API key
    BREEZE_SESSION_TOKEN    Obtained from ICICI's OAuth redirect each morning
    KITE_API_KEY            Zerodha Kite API key
    KITE_ACCESS_TOKEN       Generated from Kite's request_access_token() each morning

Dry-run mode: skips live API calls, uses mock instrument master.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import csv
import io
import math
import os
import struct
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import zmq
from msle_config import cfg  # Day 9: centralised .env config

# FlatBuffers (optional; falls back to raw struct if not available)
try:
    import flatbuffers
    from flatbuffers import builder as fb_builder
    _HAS_FLATBUFFERS = True
except ImportError:
    _HAS_FLATBUFFERS = False

IST = ZoneInfo("Asia/Kolkata")

# ── Broker status constants (mirror schema.fbs BrokerStatus enum) ─────────────
BROKER_DISCONNECTED   = 0
BROKER_BREEZE_ACTIVE  = 1
BROKER_ZERODHA_ACTIVE = 2

# Nifty/BankNifty strike intervals
# Strike intervals now read from .env via config.py
NIFTY_STRIKE_INTERVAL     = cfg.nifty_strike_interval
BANKNIFTY_STRIKE_INTERVAL = cfg.banknifty_strike_interval

# ZMQ endpoint C++ listens on for AuthPayload
AUTH_ZMQ_ENDPOINT = cfg.zmq_auth_pull_addr  # from .env → ZMQ_PORT_AUTH_PULL

# Kite instrument master URL
KITE_INSTRUMENT_CSV_URL = "https://api.kite.trade/instruments"


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class BrokerTokens:
    """Resolved tokens for a single option strike."""
    breeze_symbol: str              # e.g. "NIFTY|26-Mar-2026|22000|CE"
    zerodha_instrument_token: int   # e.g. 11347714


@dataclass
class BrokerCredentials:
    breeze_api_key: str     = ""
    breeze_session: str     = ""
    kite_api_key: str       = ""
    kite_access_token: str  = ""
    status: int             = BROKER_DISCONNECTED


# ─────────────────────────────────────────────────────────────────────────────
# Instrument Master — downloads and indexes option chains from both brokers
# ─────────────────────────────────────────────────────────────────────────────

class InstrumentMaster:
    """
    In-memory index of derivative contracts from both ICICI Breeze and Zerodha.

    Kite:   Downloads instrument CSV from https://api.kite.trade/instruments
            Indexed as: (tradingsymbol_root, expiry_date, strike, opt_type) → token

    Breeze: The Breeze token *is* the symbol string itself:
            "NIFTY|DD-Mon-YYYY|STRIKE|CE"
            No download needed — we just construct it on demand.
    """

    def __init__(self) -> None:
        # (name_root, expiry, strike, opt_type) → zerodha int token
        self._zerodha_index: dict[tuple, int] = {}
        self._loaded = False

    def load(self, dry_run: bool = False) -> None:
        """Load Kite instrument master. In dry_run: use tiny synthetic dataset."""
        if dry_run:
            self._load_mock()
            self._loaded = True
            return

        print("[INSTRUMENTS] Downloading Kite instrument master...", flush=True)
        try:
            req = urllib.request.Request(
                KITE_INSTRUMENT_CSV_URL,
                headers={"User-Agent": "MSLE/2.0"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8")
            self._parse_kite_csv(raw)
            self._loaded = True
            print(f"[INSTRUMENTS] Loaded {len(self._zerodha_index)} derivative contracts",
                  flush=True)
        except Exception as exc:
            print(f"[INSTRUMENTS] WARNING: Could not load Kite master: {exc}", flush=True)
            print("[INSTRUMENTS] Falling back to mock dataset", flush=True)
            self._load_mock()
            self._loaded = True

    def _parse_kite_csv(self, raw_csv: str) -> None:
        reader = csv.DictReader(io.StringIO(raw_csv))
        for row in reader:
            # Only index NFO (NSE F&O) options (CE/PE)
            if row.get("exchange") != "NFO":
                continue
            instrument_type = row.get("instrument_type", "")
            if instrument_type not in ("CE", "PE"):
                continue
            try:
                name = row["name"].upper()            # e.g. "NIFTY"
                expiry = datetime.strptime(row["expiry"], "%Y-%m-%d").date()
                strike = int(float(row["strike"]))
                token  = int(row["instrument_token"])
                key = (name, expiry, strike, instrument_type)
                self._zerodha_index[key] = token
            except (KeyError, ValueError):
                continue

    def _load_mock(self) -> None:
        """Synthetic data for --dry-run and unit tests."""
        today = date.today()
        # Next Thursday expiry
        days_until_thursday = (3 - today.weekday()) % 7 or 7
        weekly_expiry = today + timedelta(days=days_until_thursday)

        for strike in range(21000, 24001, 50):
            for opt in ("CE", "PE"):
                key = ("NIFTY", weekly_expiry, strike, opt)
                # Synthetic token: 10_000_000 + strike * 10 + (0 if CE else 1)
                self._zerodha_index[key] = 10_000_000 + strike * 10 + (0 if opt == "CE" else 1)

        for strike in range(44000, 52001, 100):
            for opt in ("CE", "PE"):
                key = ("BANKNIFTY", weekly_expiry, strike, opt)
                self._zerodha_index[key] = 20_000_000 + strike * 10 + (0 if opt == "CE" else 1)

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_atm_tokens(
        self,
        spot_price: float,
        expiry: date,
        opt_type: str,          # "CE" or "PE"
        underlying: str = "NIFTY",
    ) -> BrokerTokens:
        """
        Resolve a generic "NIFTY ATM CE" request into both broker tokens.

        ATM strike rounding:
            Nifty:     nearest 50
            BankNifty: nearest 100

        Returns:
            BrokerTokens(breeze_symbol, zerodha_instrument_token)

        Raises:
            KeyError if the (underlying, expiry, strike, opt_type) combo
            is not found in the Zerodha instrument master.
        """
        if not self._loaded:
            raise RuntimeError("InstrumentMaster.load() must be called first")

        opt_type = opt_type.upper()
        underlying = underlying.upper()
        interval = (
            BANKNIFTY_STRIKE_INTERVAL if "BANK" in underlying
            else NIFTY_STRIKE_INTERVAL
        )

        atm_strike = int(round(spot_price / interval) * interval)

        # ── Zerodha token ──────────────────────────────────────────────────
        key = (underlying, expiry, atm_strike, opt_type)
        zerodha_token = self._zerodha_index.get(key)
        if zerodha_token is None:
            raise KeyError(
                f"No Zerodha token for {underlying} {atm_strike}{opt_type} "
                f"expiry={expiry}. Is instrument master up to date?"
            )

        # ── Breeze symbol: constructed, never a lookup ─────────────────────
        # ICICI Breeze format: "SYMBOL|DD-Mon-YYYY|STRIKE|TYPE"
        expiry_str = expiry.strftime("%-d-%b-%Y")   # e.g. "26-Mar-2026"
        breeze_sym = f"{underlying}|{expiry_str}|{atm_strike}|{opt_type}"

        return BrokerTokens(
            breeze_symbol=breeze_sym,
            zerodha_instrument_token=zerodha_token,
        )

    def nearest_weekly_expiry(self, from_date: Optional[date] = None) -> date:
        """Return next Thursday (NSE weekly options expiry)."""
        d = from_date or date.today()
        days_ahead = (3 - d.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        return d + timedelta(days=days_ahead)


# ─────────────────────────────────────────────────────────────────────────────
# Broker Authentication
# ─────────────────────────────────────────────────────────────────────────────

def _authenticate_breeze(creds: BrokerCredentials, dry_run: bool) -> bool:
    """Log in to ICICI Breeze. Returns True on success."""
    api_key = creds.breeze_api_key or cfg.breeze_api_key
    session  = creds.breeze_session or cfg.breeze_session_token

    if not api_key or not session:
        print("[AUTH] Breeze: missing BREEZE_API_KEY or BREEZE_SESSION_TOKEN", flush=True)
        return False

    if dry_run:
        print(f"[AUTH] (dry-run) Breeze auth OK — key={api_key[:6]}... session={session[:6]}...",
              flush=True)
        creds.breeze_api_key = api_key
        creds.breeze_session  = session
        return True

    try:
        from breeze_connect import BreezeConnect  # type: ignore
        breeze = BreezeConnect(api_key=api_key)
        breeze.generate_session(api_secret="", session_token=session)
        hist = breeze.get_historical_data_v2(
            interval="1minute",
            from_date=datetime.now(IST).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            to_date=datetime.now(IST).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            stock_code="NIFTY",
            exchange_code="NFO",
            product_type="options",
            expiry_date="",
            right="call",
            strike_price="",
        )
        print(f"[AUTH] Breeze connected. Sample response type: {type(hist)}", flush=True)
        creds.breeze_api_key = api_key
        creds.breeze_session  = session
        return True
    except Exception as exc:
        print(f"[AUTH] Breeze ERROR: {exc}", flush=True)
        return False


def _authenticate_kite(creds: BrokerCredentials, dry_run: bool) -> bool:
    """Validate Zerodha Kite access token. Returns True on success."""
    api_key    = creds.kite_api_key    or cfg.kite_api_key
    acc_token  = creds.kite_access_token or cfg.kite_access_token

    if not api_key or not acc_token:
        print("[AUTH] Kite: missing KITE_API_KEY or KITE_ACCESS_TOKEN", flush=True)
        return False

    if dry_run:
        print(f"[AUTH] (dry-run) Kite auth OK — key={api_key[:6]}... token={acc_token[:6]}...",
              flush=True)
        creds.kite_api_key       = api_key
        creds.kite_access_token  = acc_token
        return True

    try:
        from kiteconnect import KiteConnect  # type: ignore
        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(acc_token)
        profile = kite.profile()
        print(f"[AUTH] Kite connected: {profile.get('user_name', 'unknown')}", flush=True)
        creds.kite_api_key       = api_key
        creds.kite_access_token  = acc_token
        return True
    except Exception as exc:
        print(f"[AUTH] Kite ERROR: {exc}", flush=True)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# AuthPayload ZMQ Push  (Python → C++ on port 5558)
# ─────────────────────────────────────────────────────────────────────────────

def _pack_auth_payload_raw(creds: BrokerCredentials) -> bytes:
    """
    Pack AuthPayload as a length-prefixed TLV without FlatBuffers dependency.

    Layout (little-endian):
        [1B broker_status]
        [2B len][Nbytes breeze_api_key]
        [2B len][Nbytes breeze_session_token]
        [2B len][Nbytes kite_api_key]
        [2B len][Nbytes kite_access_token]
    """
    def _field(s: str) -> bytes:
        b = s.encode()
        return struct.pack("<H", len(b)) + b

    return (
        struct.pack("<B", creds.status)
        + _field(creds.breeze_api_key)
        + _field(creds.breeze_session)
        + _field(creds.kite_api_key)
        + _field(creds.kite_access_token)
    )


def push_auth_payload(creds: BrokerCredentials, endpoint: str = AUTH_ZMQ_ENDPOINT,
                      dry_run: bool = False) -> None:
    """Send AuthPayload to C++ engine over ZMQ PUSH socket."""
    payload = _pack_auth_payload_raw(creds)

    if dry_run:
        print(f"[ZMQ] (dry-run) Would push {len(payload)} bytes to {endpoint}", flush=True)
        print(f"[ZMQ] (dry-run) broker_status={creds.status}  "
              f"breeze_key={creds.breeze_api_key[:6]}...  "
              f"kite_key={creds.kite_api_key[:6]}...", flush=True)
        return

    ctx  = zmq.Context.instance()
    sock = ctx.socket(zmq.PUSH)
    sock.setsockopt(zmq.LINGER, 1000)
    sock.connect(endpoint)
    time.sleep(0.05)  # Let C++ PULL socket bind first
    sock.send(payload)
    sock.close()
    print(f"[ZMQ] AuthPayload pushed ({len(payload)} bytes) → {endpoint}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main morning ritual
# ─────────────────────────────────────────────────────────────────────────────

def run_morning_ritual(dry_run: bool = False) -> BrokerCredentials:
    """
    Full 08:30 IST morning ritual.
    1. Authenticate Breeze (primary)
    2. Authenticate Kite (fallback)
    3. Load instrument master
    4. Push AuthPayload to C++

    Returns populated BrokerCredentials.
    """
    print("════════════════════════════════════════════════════════", flush=True)
    print("  MSLE v2 — Day 9 Morning Ritual  (08:30 IST)", flush=True)
    print("════════════════════════════════════════════════════════", flush=True)

    creds = BrokerCredentials()

    breeze_ok = _authenticate_breeze(creds, dry_run)
    kite_ok   = _authenticate_kite(creds, dry_run)

    if breeze_ok:
        creds.status = BROKER_BREEZE_ACTIVE
        print("[INIT] Primary: ICICI Breeze ACTIVE", flush=True)
    elif kite_ok:
        creds.status = BROKER_ZERODHA_ACTIVE
        print("[INIT] Warning: Breeze failed. Running on Zerodha only (no primary failover)",
              flush=True)
    else:
        creds.status = BROKER_DISCONNECTED
        print("\n[INIT] WARNING: Both Indian brokers failed auth.")
        print("[INIT] Engine will start in CRYPTO-ONLY mode (Binance).", flush=True)

    if breeze_ok or kite_ok:
        master = InstrumentMaster()
        master.load(dry_run=dry_run)

        # Demo: resolve ATM tokens for today's nearest expiry
        try:
            expiry = master.nearest_weekly_expiry()
            spot   = 22500.0  # In production: fetch from WebSocket or REST
            tokens = master.get_atm_tokens(spot, expiry, "CE", "NIFTY")
            print(f"[INSTRUMENTS] Sample ATM CE: breeze='{tokens.breeze_symbol}'  "
                  f"zerodha_token={tokens.zerodha_instrument_token}", flush=True)
        except Exception as exc:
            print(f"[INSTRUMENTS] Sample lookup failed: {exc}", flush=True)

    push_auth_payload(creds, dry_run=dry_run)

    print("[MORNING RITUAL] Complete. Starting engine.py...", flush=True)
    return creds


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    run_morning_ritual(dry_run=dry_run)
