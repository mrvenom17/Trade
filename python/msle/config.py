"""Loads config/risk_limits.json and config/session_xauusd.json into frozen dataclasses."""
import json
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@dataclass(frozen=True)
class RiskLimits:
    symbol: str
    magic: int
    initial_balance: float
    daily_loss_pct: float
    overall_loss_pct: float
    day_reset_tz: ZoneInfo
    day_reset_time: time
    max_consecutive_losses: int
    spread_median_mult: float
    max_spread_points: float
    spread_window_s: float
    spread_min_samples: int
    risk_per_trade_pct: float
    kelly_fraction: float          # 0 disables Kelly scaling
    sl_atr_min: float
    sl_atr_max: float
    sl_slippage_mult: float        # worst-case SL fill as a multiple of the stop, for drawdown headroom
    commission_per_lot: float      # round trip, account currency
    max_volume: float
    max_intent_age_s: float


@dataclass(frozen=True)
class Session:
    tz: ZoneInfo
    weekdays: tuple[int, ...]      # Monday = 0
    windows: tuple[tuple[time, time], ...]
    rollover_tz: ZoneInfo
    rollover_time: time
    rollover_before_min: int
    rollover_after_min: int
    flatten_tz: ZoneInfo
    flatten_time: time


def _conv(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if k.endswith("_tz") or k == "tz":
            v = ZoneInfo(v)
        elif k.endswith("_time"):
            v = time.fromisoformat(v)
        elif k == "windows":
            v = tuple((time.fromisoformat(a), time.fromisoformat(b)) for a, b in v)
        elif k == "weekdays":
            v = tuple(v)
        out[k] = v
    return out


def load_risk(path: Path = CONFIG_DIR / "risk_limits.json", **override) -> RiskLimits:
    r = RiskLimits(**_conv({**json.loads(Path(path).read_text()), **override}))
    assert 0 < r.daily_loss_pct < r.overall_loss_pct < 100, "need 0 < daily < overall loss %"
    assert 0 < r.risk_per_trade_pct < r.daily_loss_pct, "per-trade risk must be below the daily cap"
    assert r.sl_atr_min < r.sl_atr_max and r.sl_slippage_mult >= 1
    return r


def load_session(path: Path = CONFIG_DIR / "session_xauusd.json", **override) -> Session:
    s = Session(**_conv({**json.loads(Path(path).read_text()), **override}))
    assert s.windows and all(a < b for a, b in s.windows), "session windows must be non-empty, start < end"
    assert list(s.windows) == sorted(s.windows), "session windows must be sorted"
    return s
