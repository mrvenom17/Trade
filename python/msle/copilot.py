"""Manual-execution co-pilot (execution_mode "copilot_alert_only"): computes signals, lot sizes, stops and the
account's rule checks, and turns them into trade tickets for the operator, who places every order by hand in MT5.
Nothing here can send an order: the feeds expose read-only calls, and there is no order code in this module
(tests/test_copilot.py checks the source). The live engine refuses to run against real MT5 in this mode.

Config (validated here, edited from the dashboard through config_manager):
  config/account_profile.json   account rules (default: Alpha Capital Direct $2,500)
  config/strategies.json        per-strategy live parameters (only rules with a live signal can be enabled)
Ledger: without a readable MT5 account the balance is the profile balance + the P&L of fills the operator logged
(journal events copilot_fill / copilot_close). Day = daily_reset_utc to daily_reset_utc.
"""
import json
import logging
import re
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import CONFIG_DIR
from .features import NY
from .strategies import atr_rules

log = logging.getLogger("msle.copilot")

SEAL = datetime(2025, 1, 1, tzinfo=UTC)
HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
LIVE_RULES = tuple(atr_rules.KIND)                     # rules with a live signal
KNOWN = ("xau_ny_mom", "nas100_open_mom", "usdjpy_brk_long", "eurusd_fade_short", "wti_sma_short",
         "xau_ny_typ_mom", "usdjpy_lon_trend_mom", "nas100_follow_usdjpy", "noise_area", "gotobi_postfix_short")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _hhmm(v):
    if v is not None and not HHMM.match(v):
        raise ValueError(f"{v!r}: time must be HH:MM (24 h)")
    return v


Pct = Annotated[float, Field(gt=0, le=50)]


class AccountProfile(Strict):
    name: Annotated[str, Field(min_length=1, max_length=80)] = "Alpha Capital Direct $2,500"
    balance: Annotated[float, Field(gt=0, le=10_000_000)] = 2500.0
    daily_loss_pct: Pct = 3.0
    daily_loss_base: Literal["initial", "day_start"] = "initial"      # limit = pct of the starting or day-start balance
    daily_reset_utc: str = "22:01"
    trailing_dd_pct: Pct = 5.0
    dd_mode: Literal["trailing_closed_intraday"] = "trailing_closed_intraday"   # floor trails the closed-balance high
    trailing_lock_at_start: bool = True
    max_risk_per_asset_pct: Pct = 1.0
    per_asset_safety_usd: Annotated[float, Field(gt=0)] = 22.0
    asset_reopen_cooldown_min: Annotated[int, Field(ge=0, le=240)] = 10
    consistency_best_day_pct: Annotated[float, Field(gt=0, le=100)] = 15.0
    daily_profit_cap_usd: Annotated[float, Field(ge=0)] = 0.0       # 0 = off; at the cap: close all, no new entries
    payout_buffer_pct: Annotated[float, Field(ge=0, le=50)] = 3.0
    payout_min_profit_pct: Annotated[float, Field(ge=0, le=50)] = 1.0
    max_lot_per_position: Annotated[float, Field(gt=0, le=100)] = 1.25
    news_blackout_min: Annotated[int, Field(ge=0, le=120)] = 5
    no_weekend_holds: bool = True
    inactivity_days: Annotated[int, Field(ge=1, le=365)] = 30
    execution_mode: Literal["copilot_alert_only"] = "copilot_alert_only"     # the only mode: no automated orders
    pause_new_tickets: bool = False                                 # master switch: every new entry refused (hard)

    @field_validator("daily_reset_utc")
    @classmethod
    def _reset(cls, v):
        return _hhmm(v)

    @model_validator(mode="after")
    def _caps(self):
        cap = self.balance * self.max_risk_per_asset_pct / 100
        if self.per_asset_safety_usd > cap:
            raise ValueError(f"per_asset_safety_usd {self.per_asset_safety_usd} is above the per-asset cap ${cap:.2f}")
        if self.daily_loss_pct >= self.trailing_dd_pct + 50:
            raise ValueError("daily_loss_pct looks wrong")
        return self


class StrategyParams(Strict):
    enabled: bool = False
    symbol: Annotated[str, Field(pattern=r"^[A-Za-z0-9._#-]{2,20}$")]
    contract_size: Annotated[float, Field(gt=0, le=1_000_000)]
    point: Annotated[float, Field(gt=0, le=10)]
    min_lot: Annotated[float, Field(gt=0, le=100)] = 0.01
    lot_step: Annotated[float, Field(gt=0, le=100)] = 0.01
    risk_pct: Annotated[float, Field(ge=0.05, le=1.0)] = 0.25
    max_spread_pts: Annotated[float, Field(gt=0, le=100_000)] | None = None
    max_spread_pips: Annotated[float, Field(gt=0, le=1000)] | None = None    # 1 pip = 10 points; wins over pts
    atr_period: Annotated[int, Field(ge=2, le=100)] = 14
    trigger_atr_mult: Annotated[float, Field(ge=0, le=5)] = 0.2
    stop_atr_mult: Annotated[float, Field(gt=0, le=5)] = 0.5
    ref_time_et: str | None = None
    entry_window_et: tuple[str, str] | None = None            # gotobi_postfix_short runs on fixed JST times
    exit_time_et: str | None = None
    catastrophe_stop_r: Annotated[float, Field(ge=0.5, le=5)] | None = None

    @field_validator("ref_time_et", "exit_time_et")
    @classmethod
    def _times(cls, v):
        return _hhmm(v)

    @field_validator("entry_window_et")
    @classmethod
    def _w(cls, v):
        for x in v or ():
            _hhmm(x)
        return v

    @model_validator(mode="after")
    def _spread(self):
        if self.max_spread_pts is None and self.max_spread_pips is None:
            raise ValueError("max_spread_pts or max_spread_pips is required")
        return self

    def spread_limit_pts(self) -> float:
        return self.max_spread_pips * 10 if self.max_spread_pips is not None else self.max_spread_pts


class StrategiesFile(Strict):
    strategies: dict[str, StrategyParams]

    @field_validator("strategies")
    @classmethod
    def _known(cls, v):
        if bad := sorted(set(v) - set(KNOWN)):
            raise ValueError(f"unknown strategies {bad}; known: {list(KNOWN)}")
        if bad := sorted(k for k, s in v.items() if s.enabled and k not in LIVE_RULES):
            raise ValueError(f"{bad} have no live signal yet; only {list(LIVE_RULES)} can be enabled")
        for k, s in v.items():
            if atr_rules.KIND.get(k) in ("momentum", "fade") and not s.ref_time_et:
                raise ValueError(f"{k}: ref_time_et is required")
            if atr_rules.KIND.get(k) not in ("gotobi", None) and not (s.entry_window_et and s.exit_time_et):
                raise ValueError(f"{k}: entry_window_et and exit_time_et are required")
            if k == "noise_area" and s.catastrophe_stop_r is None:
                raise ValueError("noise_area: catastrophe_stop_r is required")
        return v


def load_profile(path: Path = CONFIG_DIR / "account_profile.json") -> AccountProfile:
    return AccountProfile.model_validate(json.loads(Path(path).read_text()))


def load_strategies(path: Path = CONFIG_DIR / "strategies.json") -> StrategiesFile:
    return StrategiesFile.model_validate(json.loads(Path(path).read_text()))


# ---- sizing ------------------------------------------------------------------------------------------------
def lots_for(target_usd, risk_1lot_usd, min_lot=0.01, step=0.01, max_lot=1.25, safety_usd=22.0):
    """(lots, note). Rounds down to the step (never above the target); below min_lot it takes min_lot only if that
    risks <= safety_usd (a min-lot overshoot of the target), else 0 = skip."""
    if not risk_1lot_usd or risk_1lot_usd <= 0 or not np.isfinite(risk_1lot_usd):
        return 0.0, "no stop distance"
    raw = min(np.floor(target_usd / risk_1lot_usd / step + 1e-9) * step, max_lot)
    raw = np.floor(raw / step + 1e-9) * step
    if raw >= min_lot - 1e-12:
        return round(float(raw), 8), f"{raw:.2f} lot = ${raw * risk_1lot_usd:.2f} (target ${target_usd:.2f})"
    if min_lot * risk_1lot_usd <= safety_usd:
        return float(min_lot), (f"min lot {min_lot:.2f} = ${min_lot * risk_1lot_usd:.2f}, above the "
                                f"${target_usd:.2f} target (min-lot overshoot)")
    return 0.0, f"min lot {min_lot:.2f} risks ${min_lot * risk_1lot_usd:.2f} > ${safety_usd:.2f} safety cap: skip"


# ---- account -----------------------------------------------------------------------------------------------
def reset_s(profile) -> int:
    h, m = map(int, profile.daily_reset_utc.split(":"))
    return h * 3600 + m * 60


def day_key(t, profile) -> int:
    return (int(t) - reset_s(profile)) // 86400


def ledger(events: list[dict]) -> tuple[dict, list]:
    """(open fills by ticket id, closed [(t, pnl, symbol)]) from journal events copilot_fill / copilot_close."""
    fills = {e["ticket_id"]: e for e in events if e["kind"] == "copilot_fill"}
    closed = []
    for e in events:
        if e["kind"] == "copilot_close" and e["ticket_id"] in fills:
            closed.append((datetime.fromisoformat(e["ts"]).timestamp(), e["pnl"], fills[e["ticket_id"]]["symbol"]))
    shut = {e["ticket_id"] for e in events if e["kind"] == "copilot_close"}
    return {k: v for k, v in fills.items() if k not in shut}, closed


def usd_per_quote(symbol: str, price: float) -> float:
    """USD per 1 unit of the quote currency: 1 / price for USDxxx (USDJPY: P&L is in JPY), else 1 (xxxUSD)."""
    s = symbol.upper()
    return 1.0 / price if s.startswith("USD") and not s.startswith("USDX") and price else 1.0


def pnl_usd(side, entry, exit_, lots, contract, symbol: str = "") -> float:
    return float((exit_ - entry) * side * lots * contract * usd_per_quote(symbol, exit_))


def account(profile: AccountProfile, events: list[dict], quotes: dict, now: float, mt5: dict | None = None) -> dict:
    start = profile.balance
    open_, closed = ledger(events)
    closed.sort()
    bal = start + sum(p for _, p, _ in closed)
    run, hwm = start, start
    for _, p, _ in closed:
        run += p
        hwm = max(hwm, run)
    if mt5:                                             # a readable MT5 account wins over the manual ledger
        bal, hwm = mt5["balance"], max(hwm, mt5["balance"])
    today = day_key(now, profile)
    daily: dict[int, float] = {}
    for t, p, _ in closed:
        daily[day_key(t, profile)] = daily.get(day_key(t, profile), 0.0) + p
    day_start = bal - daily.get(today, 0.0)
    floating, per_asset = 0.0, {}
    for f in open_.values():
        q = quotes.get(f["symbol"])
        px = (q["bid"] if f["side"] > 0 else q["ask"]) if q else f["entry"]
        fl = pnl_usd(f["side"], f["entry"], px, f["lots"], f["contract_size"], f["symbol"])
        floating += fl
        a = per_asset.setdefault(f["symbol"], {"open_risk_usd": 0.0, "floating_usd": 0.0, "positions": 0})
        a["open_risk_usd"] += (abs(f["entry"] - f["stop"]) * f["lots"] * f["contract_size"]
                               * usd_per_quote(f["symbol"], f["stop"])) if f.get("stop") else 0.0
        a["floating_usd"] += fl
        a["positions"] += 1
    equity = mt5["equity"] if mt5 else bal + floating
    trail = hwm - start * profile.trailing_dd_pct / 100
    if profile.trailing_lock_at_start:
        trail = min(trail, start)
    daily_floor = day_start - (day_start if profile.daily_loss_base == "day_start" else start) * profile.daily_loss_pct / 100
    day_pnl = daily.get(today, 0.0) + (equity - bal)                   # closed today + floating
    cap_hit = profile.daily_profit_cap_usd > 0 and day_pnl >= profile.daily_profit_cap_usd
    total = bal - start
    prev_total = total - daily.get(today, 0.0)
    best = max(daily.values(), default=0.0)
    c = profile.consistency_best_day_pct / 100
    max_today = c * prev_total / (1 - c) if prev_total > 0 else 0.0
    target = start * (profile.payout_buffer_pct + profile.payout_min_profit_pct) / 100
    nxt = (today + 1) * 86400 + reset_s(profile)
    last_fill = max((datetime.fromisoformat(e["ts"]).timestamp() for e in events if e["kind"] == "copilot_fill"),
                    default=None)
    cap = start * profile.max_risk_per_asset_pct / 100
    return {"balance": bal, "equity": equity, "floating": floating, "hwm": hwm, "source": "mt5" if mt5 else "ledger",
            "day_start": day_start, "daily_floor": daily_floor, "daily_room": equity - daily_floor,
            "day_pnl": day_pnl, "profit_cap": profile.daily_profit_cap_usd, "profit_cap_hit": cap_hit,
            "trail_floor": trail, "trail_room": equity - trail, "reset_utc": datetime.fromtimestamp(nxt, UTC).isoformat(),
            "reset_in_s": nxt - now, "today_profit": daily.get(today, 0.0), "best_day": best, "total_profit": total,
            "best_day_share": best / total if total > 0 else None, "consistency_pct": profile.consistency_best_day_pct,
            "max_safe_profit_today": max(0.0, max_today - daily.get(today, 0.0)),
            "payout_target": target, "payout_progress": total / target if target else None,
            "payout_eligible": total >= target and (best <= c * total),
            "per_asset": per_asset, "per_asset_cap": cap, "open_positions": len(open_),
            "days_since_fill": (now - last_fill) / 86400 if last_fill else None, "inactivity_days": profile.inactivity_days}


# ---- tickets -----------------------------------------------------------------------------------------------
def weekend_ok(exit_utc) -> bool:
    """Exit before the Friday 17:00 ET close."""
    if exit_utc is None:
        return True
    loc = datetime.fromtimestamp(exit_utc, UTC).astimezone(NY)
    return loc.weekday() < 4 or (loc.weekday() == 4 and loc.time() < time(17)) or loc.weekday() == 6


def ticket(sig: dict, p: StrategyParams, profile: AccountProfile, acct: dict, quote: dict | None, news_block,
           events: list[dict], now: float) -> dict:
    tid = f"{sig['strategy']}:{sig['t_signal']}:{sig['action']}"
    t = {**sig, "id": tid, "contract_size": p.contract_size}
    if sig["action"] == "exit":
        t.update(checks=[{"name": "close the open position", "ok": True, "hard": False, "detail": "signal exit"}],
                 approved=True, lots=None, risk_usd=None)
        return t
    risk_1lot = sig["stop_dist"] * p.contract_size * usd_per_quote(p.symbol, sig["stop"])     # at the stop price
    target = p.risk_pct / 100 * acct["balance"]
    lots, note = lots_for(target, risk_1lot, p.min_lot, p.lot_step, profile.max_lot_per_position,
                          profile.per_asset_safety_usd)
    risk = lots * risk_1lot
    cap = acct["per_asset_cap"]
    asset = acct["per_asset"].get(p.symbol, {"open_risk_usd": 0.0})
    win = profile.asset_reopen_cooldown_min * 60
    recent = sum(abs(e["entry"] - e["stop"]) * e["lots"] * e["contract_size"] * usd_per_quote(e["symbol"], e["stop"])
                 for e in events
                 if e["kind"] == "copilot_fill" and e["symbol"] == p.symbol and e["side"] == sig["side"] and e.get("stop")
                 and now - datetime.fromisoformat(e["ts"]).timestamp() <= win)
    spread = (quote["ask"] - quote["bid"]) / p.point if quote else None
    ck = [("new tickets", not profile.pause_new_tickets, True,
           "PAUSED (Command Center master switch)" if profile.pause_new_tickets else "allowed"),
          ("entry window", now <= sig["act_by_utc"], True,
           f"act by {datetime.fromtimestamp(sig['act_by_utc'], UTC).astimezone(NY):%H:%M} ET"),
          (("news ±%d min" % profile.news_blackout_min, not news_block, True, news_block or "clear") if news_block != "replay"
           else ("news ±%d min" % profile.news_blackout_min, False, False, "replay: no historical calendar, check it yourself")),
          ("spread", spread is not None and spread <= p.spread_limit_pts(), True,
           (f"{spread / 10:.1f} / {p.max_spread_pips:.1f} pips" if p.max_spread_pips is not None
            else f"{spread:.0f} / {p.max_spread_pts:.0f} pts") if spread is not None else "no quote"),
          ("lot step", lots > 0, True, note),
          ("max lot", lots <= profile.max_lot_per_position, True, f"{lots:.2f} / {profile.max_lot_per_position:.2f}"),
          (f"per-asset ${cap:.0f}", asset["open_risk_usd"] + risk <= cap, True,
           f"open ${asset['open_risk_usd']:.2f} + ${risk:.2f} / ${cap:.2f}"),
          (f"{profile.asset_reopen_cooldown_min}-min same asset + side", recent + risk <= cap, True,
           f"${recent:.2f} + ${risk:.2f} / ${cap:.2f}"),
          ("daily loss room", acct["equity"] - risk >= acct["daily_floor"], True,
           f"equity ${acct['equity']:.2f} - ${risk:.2f} vs floor ${acct['daily_floor']:.2f}"),
          ("trailing room", acct["equity"] - risk >= acct["trail_floor"], True,
           f"floor ${acct['trail_floor']:.2f}"),
          (f"daily profit cap ${profile.daily_profit_cap_usd:.2f}", not acct["profit_cap_hit"], True,
           f"today ${acct['day_pnl']:+.2f}: cap reached, close everything, no new entries today" if acct["profit_cap_hit"]
           else (f"today ${acct['day_pnl']:+.2f} / ${profile.daily_profit_cap_usd:.2f}" if profile.daily_profit_cap_usd
                 else "off")),
          ("no weekend hold", weekend_ok(sig["exit_utc"]) or not profile.no_weekend_holds, True, "exit before Fri 17:00 ET"),
          ("consistency", acct["max_safe_profit_today"] > 0 or acct["total_profit"] <= 0, False,
           f"max safe profit left today ${acct['max_safe_profit_today']:.2f}" if acct["total_profit"] - acct["today_profit"] > 0
           else f"no banked profit yet: best day <= {profile.consistency_best_day_pct:g}% of total applies at payout")]
    t.update(lots=lots, risk_usd=risk, target_usd=target, spread_pts=spread,
             checks=[{"name": n, "ok": bool(ok), "hard": hard, "detail": d} for n, ok, hard, d in ck])
    t["approved"] = all(c["ok"] for c in t["checks"] if c["hard"])
    return t


# ---- feeds (read-only) -------------------------------------------------------------------------------------
class ReplayFeed:
    """Mock feed: the research M1 Parquet replayed at a chosen UTC time (2025+ refused: sealed holdout).
    Only bars that have opened by `t` are seen; the bar opening in the last minute shows only its open."""
    ALIAS = {"US100": "USATECHIDXUSD", "NAS100": "USATECHIDXUSD", "USTEC": "USATECHIDXUSD"}
    FIXED_SPREAD = {"XAUUSD": 0.25, "EURUSD": 0.15e-4}             # bid-only history, as the research

    def __init__(self, data_dir: Path, t: datetime):
        if t >= SEAL:
            raise ValueError("2025-2026 is the sealed holdout: replay time must be before 2025-01-01")
        self.dir, self.t = Path(data_dir), int(t.timestamp())
        self._bars: dict[str, dict] = {}

    def bars(self, symbol: str, days: int = 30) -> dict | None:
        if symbol in self._bars:
            return self._bars[symbol]
        import polars as pl                                                    # noqa: PLC0415
        base = symbol.upper().split(".")[0]                                  # USDJPY.pro -> USDJPY
        sym = self.ALIAS.get(base, base)                                     # NAS100.pro -> USATECHIDXUSD
        y0, y1 = datetime.fromtimestamp(self.t - days * 86400, UTC).year, datetime.fromtimestamp(self.t, UTC).year
        paths = [self.dir / f"{sym.lower()}_m1_{y}.parquet" for y in range(y0, y1 + 1)]
        if not all(p.exists() for p in paths):
            return None
        lo, hi = datetime.fromtimestamp(self.t - days * 86400, UTC), datetime.fromtimestamp(self.t, UTC)
        m1 = pl.scan_parquet(paths).filter((pl.col("ts") >= lo) & (pl.col("ts") <= hi)).collect().sort("ts")
        if not m1.height:
            return None
        b = {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64), "volume": m1["volume"].to_numpy().astype(float)}
        for x in "ohlc":
            b[f"bid_{x}"] = m1[f"bid_{x}"].to_numpy().astype(float)
            ask = m1[f"ask_{x}"].to_numpy().astype(float) if m1[f"ask_{x}"].null_count() == 0 else None
            b[f"ask_{x}"] = ask if ask is not None else b[f"bid_{x}"] + self.FIXED_SPREAD.get(sym, 0.0)
        live = b["ts"] + 60 > self.t                                           # still forming: only its open
        for s in ("bid", "ask"):
            for x in "hlc":
                b[f"{s}_{x}"][live] = b[f"{s}_o"][live]
        self._bars[symbol] = b
        return b

    def quote(self, symbol: str) -> dict | None:
        b = self.bars(symbol)
        return {"bid": float(b["bid_c"][-1]), "ask": float(b["ask_c"][-1])} if b is not None and len(b["ts"]) else None

    def account(self):
        return None

    def now(self) -> float:
        return float(self.t)


class MT5Feed:
    live = True
    """Read-only view of a logged-in MetaTrader5 terminal: rates, ticks, account. It holds the module privately
    and exposes no order call. ponytail: M1 rates carry bid OHLC + spread; ask = bid + spread x point."""

    def __init__(self, mt5_module):
        self.__mt5 = mt5_module

    def bars(self, symbol: str, days: int = 30) -> dict | None:
        mt = self.__mt5
        now = datetime.now(UTC)
        r = mt.copy_rates_range(symbol, mt.TIMEFRAME_M1, now - timedelta(days=days), now)
        info = mt.symbol_info(symbol)
        if r is None or not len(r) or info is None:
            return None
        b = {"ts": np.asarray(r["time"], dtype=np.int64), "volume": np.asarray(r["tick_volume"], dtype=float)}
        sp = np.asarray(r["spread"], dtype=float) * info.point
        for x, k in zip("ohlc", ("open", "high", "low", "close")):
            b[f"bid_{x}"] = np.asarray(r[k], dtype=float)
            b[f"ask_{x}"] = b[f"bid_{x}"] + sp
        return b

    def quote(self, symbol: str) -> dict | None:
        t = self.__mt5.symbol_info_tick(symbol)
        return {"bid": t.bid, "ask": t.ask} if t else None

    def account(self) -> dict | None:
        a = self.__mt5.account_info()
        return {"balance": a.balance, "equity": a.equity} if a else None

    def now(self) -> float:
        return datetime.now(UTC).timestamp()


class FileFeed:
    """Read-only MQL5 export (mql5/MSLE_Export.mq5, an indicator: MT5 forbids trade calls in indicators), for MT5 on
    macOS / Wine where the MetaTrader5 Python package does not exist. The indicator writes into the terminal's
    MQL5/Files every few seconds:
      msle_quotes.csv          A,<balance>,<equity>,<gmt_written>,<server_offset_s>   +   Q,<symbol>,<bid>,<ask>,<tick_server_time>,<point>
      msle_bars_<SYMBOL>.csv   <server_time>,<open>,<high>,<low>,<close>,<tick_volume>,<spread_points>   (closed M1 bars + the
                               forming bar as its open only, as ReplayFeed shows it)
    Server times minus the offset = UTC. ponytail: one offset for the whole history, so bars from before a broker DST
    switch inside the 30-day window are 1 h off; make the offset per bar if a rule ever needs exact old hours."""
    live = True

    def __init__(self, folder: Path, clock=None):
        import time as _t                                                      # noqa: PLC0415
        self.dir, self.clock, self._cache = Path(folder), clock or _t.time, {}

    def _read(self, name: str, parse):
        p = self.dir / name
        try:
            st = p.stat()
        except FileNotFoundError:
            return None
        key = (st.st_mtime_ns, st.st_size)
        if self._cache.get(name, (None,))[0] != key:
            self._cache[name] = (key, parse(p))
        return self._cache[name][1]

    @staticmethod
    def _parse_quotes(p: Path) -> dict:
        out = {"q": {}}
        for line in p.read_text(errors="replace").splitlines():
            f = line.strip().split(",")
            if f[0] == "A" and len(f) >= 5:
                out.update(balance=float(f[1]), equity=float(f[2]), written=int(f[3]), offset=int(f[4]))
            elif f[0] == "Q" and len(f) >= 6:
                out["q"][f[1]] = {"bid": float(f[2]), "ask": float(f[3]), "server_time": int(f[4]), "point": float(f[5])}
        return out

    @staticmethod
    def _parse_bars(p: Path):
        a = np.loadtxt(p, delimiter=",", ndmin=2)
        return a if a.size else None

    def quotes(self) -> dict:
        return self._read("msle_quotes.csv", self._parse_quotes) or {"q": {}}

    def bars(self, symbol: str, days: int = 30) -> dict | None:
        q = self.quotes()
        a = self._read(f"msle_bars_{symbol}.csv", self._parse_bars)
        info = q["q"].get(symbol)
        if a is None or info is None or "offset" not in q:
            return None
        ts = a[:, 0].astype(np.int64) - q["offset"]
        keep = ts >= self.now() - days * 86400
        b = {"ts": ts[keep], "volume": a[keep, 5].astype(float)}
        sp = a[keep, 6] * info["point"]
        for i, x in enumerate("ohlc", 1):
            b[f"bid_{x}"] = a[keep, i].astype(float)
            b[f"ask_{x}"] = b[f"bid_{x}"] + sp
        return b if len(b["ts"]) else None

    def quote(self, symbol: str) -> dict | None:
        q = self.quotes()["q"].get(symbol)
        return {"bid": q["bid"], "ask": q["ask"]} if q else None

    def account(self) -> dict | None:
        q = self.quotes()
        return {"balance": q["balance"], "equity": q["equity"]} if "balance" in q else None

    def now(self) -> float:
        return float(self.clock())

    def status(self) -> dict:
        q = self.quotes()
        last = max((v["server_time"] for v in q["q"].values()), default=None)
        last_utc = last - q["offset"] if last is not None and "offset" in q else None
        return {"written_utc": q.get("written"), "last_tick_utc": last_utc, "symbols": sorted(q["q"]),
                "writer_age_s": self.now() - q["written"] if q.get("written") else None,
                "tick_age_s": self.now() - last_utc if last_utc else None}


# ---- one pass ----------------------------------------------------------------------------------------------
def shadow(t: dict, p: StrategyParams, b: dict, quote: dict | None, write: bool) -> dict | None:
    """Shadow meta-labeler badge (log-only). Fail-open: any error is logged and ignored; it gets a copy of the
    ticket and its result goes only under t["shadow"], so Model 0's lots, stops, checks and approval never change."""
    if t.get("action") != "enter":
        return None
    try:
        from . import shadow_meta                                           # noqa: PLC0415
        return shadow_meta.observe(dict(t), b, quote, p.point, write)
    except Exception as e:                                                  # noqa: BLE001
        log.warning("shadow meta-labeler skipped for %s: %r", t.get("id"), e)
        return None


def snapshot(profile: AccountProfile, strats: StrategiesFile, feed, events: list[dict], news) -> dict:
    """Account view + this moment's tickets (one per enabled strategy with a signal due)."""
    now = feed.now()
    enabled = {k: s for k, s in strats.strategies.items() if s.enabled}
    quotes = {s.symbol: q for s in enabled.values() if (q := feed.quote(s.symbol))}
    acct = account(profile, events, quotes, now, feed.account())
    tickets, errors = [], []
    dt = datetime.fromtimestamp(now, UTC)
    nb = "replay" if news == "replay" else news.blocked(dt) if news else None          # any symbol (banner)
    if news and news != "replay":
        errors += [f"news: {w}" for w in news.warnings]                                 # Tentative / All Day
        if now > news.through.timestamp():
            errors.append(f"NEWS CALENDAR EXPIRED (valid through {news.through:%Y-%m-%d %H:%M} UTC): every new entry "
                          "is refused until the ForexFactory sync succeeds (Sync FF News Now) or the file is updated")
    for k, p in enabled.items():
        b = feed.bars(p.symbol)
        if b is None:
            errors.append(f"{k}: no bars for {p.symbol}")
            continue
        try:
            sig = atr_rules.signal(k, p.model_dump(), b, now)
        except ValueError as e:                               # e.g. a year the Tokyo holiday table does not cover
            errors.append(f"{k}: {e}")
            continue
        if sig:
            t = ticket(sig, p, profile, acct, quotes.get(p.symbol),
                       nb if nb == "replay" or not news else news.blocked(dt, p.symbol), events, now)
            t["shadow"] = shadow(t, p, b, quotes.get(p.symbol), write=getattr(feed, "live", False))
            tickets.append(t)
    if acct["profit_cap_hit"] and acct["open_positions"]:
        errors.append(f"daily profit cap ${profile.daily_profit_cap_usd:.2f} reached (today ${acct['day_pnl']:+.2f}): "
                      "close every open position now; no new entries until the daily reset")
    filled = {e["ticket_id"] for e in events if e["kind"] == "copilot_fill"}
    closed = {e["ticket_id"] for e in events if e["kind"] == "copilot_close"}
    skipped = {e["ticket_id"] for e in events if e["kind"] == "copilot_skip"}
    for t in tickets:
        t["status"] = ("closed" if t["id"] in closed else "executed" if t["id"] in filled else "skipped" if t["id"] in skipped
                       else "expired" if now > t["act_by_utc"] else "pending")
        t["tp_suggest"] = suggest_tp(t, profile, acct)
        t["news_in_window"] = news_in_window(t, news, now)
    return {"now_utc": datetime.fromtimestamp(now, UTC).isoformat(), "mode": profile.execution_mode,
            "profile": profile.model_dump(), "account": acct, "tickets": tickets, "errors": errors,
            "news": {"blocked": None if nb == "replay" else nb, "replay": nb == "replay",
                     "next": None if nb == "replay" else _next_news(news, now)}, "open": ledger(events)[0]}


def suggest_tp(t: dict, profile: AccountProfile, acct: dict) -> dict | None:
    """Informational take-profit at the daily profit cap: entry +/- (cap - today's closed P&L) of price. Only when no other
    position is open (otherwise the cap is shared); never changes lots, stop, checks or approval."""
    if t.get("action") == "exit" or not t.get("lots") or not profile.daily_profit_cap_usd:
        return None
    if acct["open_positions"]:
        return {"price": None, "note": "other positions open: no suggested TP (the cap is shared; watch the day P&L)"}
    room = profile.daily_profit_cap_usd - acct["today_profit"]
    if room <= 0:
        return {"price": None, "note": "daily profit cap already reached"}
    dist = room / (t["lots"] * t["contract_size"] * usd_per_quote(t["symbol"], t["entry"]))
    return {"price": t["entry"] + t["side"] * dist, "room_usd": room,
            "note": f"+${room:.2f} = ${profile.daily_profit_cap_usd:.2f} cap - ${acct['today_profit']:.2f} closed today"}


def news_in_window(t: dict, news, now: float) -> str | None:
    """A red-folder block on the ticket's symbol between now and its scheduled exit (warning only)."""
    if not news or news == "replay" or t.get("action") == "exit":
        return None
    n = news.next_event(datetime.fromtimestamp(now, UTC), t["symbol"])
    end = t.get("exit_utc") or now
    if n and n[0].timestamp() - news.before.total_seconds() <= end:
        return f"{n[1]} at {n[0]:%Y-%m-%d %H:%M} UTC falls inside this trade's window"
    return None


def _next_news(news, now):
    if not news:
        return None
    n = news.next_event(datetime.fromtimestamp(now, UTC))
    return {"utc": n[0].isoformat(), "name": n[1], "in_s": n[0].timestamp() - now} if n else None
