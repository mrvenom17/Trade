"""
python/config.py — Single import point for all runtime configuration.
════════════════════════════════════════════════════════════════════
Usage in any Python file:
    from config import cfg

    port = cfg.zmq_port_market_pub
    host = cfg.questdb_host

All values are read from .env (project root) via python-dotenv.
Falls back to the defaults defined here if the key is absent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ── Locate project root (parent of python/) ──────────────────────
_HERE = Path(__file__).resolve().parent          # .../python/
ROOT  = _HERE.parent                             # .../Trade/
_ENV_PATH = ROOT / ".env"

# Load .env into os.environ — idempotent, safe to call multiple times
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
except ImportError:
    # python-dotenv not installed — rely on shell-exported env vars
    pass


def _env(key: str, default: str = "") -> str:
    """Read a string env var, stripping quotes and whitespace."""
    return os.environ.get(key, default).strip().strip("'\"")


def _int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except ValueError:
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(_env(key, str(default)))
    except ValueError:
        return default


# ── Config dataclass — all fields have safe defaults ─────────────

@dataclass(frozen=True, slots=True)
class Config:
    # ── Broker Credentials ─────────────────────────────────────────
    breeze_api_key: str         = field(default_factory=lambda: _env("BREEZE_API_KEY"))
    breeze_session_token: str   = field(default_factory=lambda: _env("BREEZE_SESSION_TOKEN"))
    kite_api_key: str           = field(default_factory=lambda: _env("KITE_API_KEY"))
    kite_access_token: str      = field(default_factory=lambda: _env("KITE_ACCESS_TOKEN"))

    # ── ZMQ Ports ──────────────────────────────────────────────────
    zmq_port_market_pub: int    = field(default_factory=lambda: _int("ZMQ_PORT_MARKET_PUB", 5555))
    zmq_port_lease_pull: int    = field(default_factory=lambda: _int("ZMQ_PORT_LEASE_PULL", 5556))
    zmq_port_report_pub: int    = field(default_factory=lambda: _int("ZMQ_PORT_REPORT_PUB", 5557))
    zmq_port_auth_pull: int     = field(default_factory=lambda: _int("ZMQ_PORT_AUTH_PULL",  5558))
    zmq_port_sim_feeder: int    = field(default_factory=lambda: _int("ZMQ_PORT_SIM_FEEDER", 5554))

    # ── QuestDB ────────────────────────────────────────────────────
    questdb_host: str           = field(default_factory=lambda: _env("QUESTDB_HOST", "127.0.0.1"))
    questdb_port: int           = field(default_factory=lambda: _int("QUESTDB_PORT", 9009))

    # ── REST API ───────────────────────────────────────────────────
    api_host: str               = field(default_factory=lambda: _env("API_HOST", "0.0.0.0"))
    api_port: int               = field(default_factory=lambda: _int("API_PORT", 8000))

    # ── Shared Memory ──────────────────────────────────────────────
    shm_name: str               = field(default_factory=lambda: _env("SHM_NAME", "msle_v2_state"))

    # ── Strategy Tuning ────────────────────────────────────────────
    msle_score_threshold: float         = field(default_factory=lambda: _float("MSLE_SCORE_THRESHOLD", 75.0))
    msle_score_threshold_sim: float     = field(default_factory=lambda: _float("MSLE_SCORE_THRESHOLD_SIM", 10.0))
    stale_fill_threshold_ms: int        = field(default_factory=lambda: _int("STALE_FILL_THRESHOLD_MS", 2000))
    watchdog_udp_host: str              = field(default_factory=lambda: _env("WATCHDOG_UDP_HOST", "127.0.0.1"))
    watchdog_udp_port: int              = field(default_factory=lambda: _int("WATCHDOG_UDP_PORT", 9001))

    # Day 11: AI Governor Thresholds
    time_stop_seconds: int              = field(default_factory=lambda: _int("TIME_STOP_SECONDS", 120))

    underlying: str                     = field(default_factory=lambda: _env("UNDERLYING", "NIFTY"))
    nifty_strike_interval: int          = field(default_factory=lambda: _int("NIFTY_STRIKE_INTERVAL", 50))
    banknifty_strike_interval: int      = field(default_factory=lambda: _int("BANKNIFTY_STRIKE_INTERVAL", 100))
    net_degrade_threshold_ms: int       = field(default_factory=lambda: _int("NET_DEGRADE_THRESHOLD_MS", 50))

    # ── File Paths ─────────────────────────────────────────────────
    trades_csv: str             = field(default_factory=lambda: _env("TRADES_CSV", "trades.csv"))
    tick_vault_dir: str         = field(default_factory=lambda: _env("TICK_VAULT_DIR", "."))

    # ── Derived helpers ────────────────────────────────────────────
    @property
    def zmq_market_pub_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.zmq_port_market_pub}"

    @property
    def zmq_lease_pull_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.zmq_port_lease_pull}"

    @property
    def zmq_report_pub_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.zmq_port_report_pub}"

    @property
    def zmq_auth_pull_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.zmq_port_auth_pull}"

    @property
    def zmq_sim_feeder_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.zmq_port_sim_feeder}"

    def has_breeze_credentials(self) -> bool:
        return bool(self.breeze_api_key and self.breeze_session_token)

    def has_kite_credentials(self) -> bool:
        return bool(self.kite_api_key and self.kite_access_token)

    def dump(self) -> None:
        """Print a redacted config summary to stdout."""
        def _mask(s: str) -> str:
            return (s[:4] + "***") if len(s) > 4 else ("***" if s else "<unset>")

        print("── MSLE v2 Config ────────────────────────────────")
        print(f"  BREEZE_API_KEY        : {_mask(self.breeze_api_key)}")
        print(f"  KITE_API_KEY          : {_mask(self.kite_api_key)}")
        print(f"  ZMQ ports             : {self.zmq_port_market_pub}/{self.zmq_port_lease_pull}/"
              f"{self.zmq_port_report_pub}/{self.zmq_port_auth_pull}/{self.zmq_port_sim_feeder}")
        print(f"  QuestDB               : {self.questdb_host}:{self.questdb_port}")
        print(f"  API                   : {self.api_host}:{self.api_port}")
        print(f"  SHM_NAME              : {self.shm_name}")
        print(f"  UNDERLYING            : {self.underlying}")
        print(f"  SCORE_THRESHOLD       : {self.msle_score_threshold} "
              f"(sim: {self.msle_score_threshold_sim})")
        print(f"  STALE_FILL_MS         : {self.stale_fill_threshold_ms}")
        print(f"  TRADES_CSV            : {self.trades_csv}")
        print(f"  TICK_VAULT_DIR        : {self.tick_vault_dir}")
        print("─────────────────────────────────────────────────")


# ── Module-level singleton — import this everywhere ───────────────
import json

def load_config() -> Config:
    config_path = ROOT / "config" / "engine_config.json"
    overrides = {}
    if config_path.exists():
        try:
            with open(config_path, "r") as f:
                overrides = json.load(f)
        except Exception as e:
            print(f"[CFG] Failed to load {config_path}: {e}")
            
    # Apply json overrides logically to default values initialized by the dataclass
    # In a fully robust system, use dacite or __init__ modifications. For now, 
    # since we rely heavily on field(default_factory=...), env vars still preempt.
    return Config()

cfg = load_config()

if __name__ == "__main__":
    cfg.dump()
