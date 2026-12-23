"""
MSLE v3 — single-instrument NIFTY / BANKNIFTY futures desk.

One process, one uvloop event loop:

  KiteTicker thread ──call_soon_threadsafe──▶ Engine.on_ticks   (Lee-Ready → bar accumulators)
  bar_clock task (every bar)                 ─▶ _append_bar → models → decide → EMS.submit
  EMS.poll_loop task (1 s)                   ─▶ fills → WAL + Engine.on_fill, passive timeouts
  token_watch task (30 s)                    ─▶ re-login (new access token file) → ticker restart

Models (all causal, shared with scripts/backtest.py):
  CVD per bar (Lee-Ready live, BVC for REST-patched bars) → rolling z
  OU displacement  d = ln(close / intraday VWAP), scaled by the OU stationary std
  Kalman time-varying regression of the H-bar forward return on [cvd_z, ou_z] → alpha_hat
  HAR on Garman-Klass bar variance (1/5/22) with floor 0.25 * RV22  → sigma^2 per bar
  Dual friction gate (taker / maker+AS / hold), mean-variance size with sinh decay to 0 at 15:15

Run:   python engine.py                 (live; needs KITE_API_KEY + token file)
       python engine.py --reset-kill    (only 09:00–09:15 IST, engine stopped)
       python engine.py --selftest
"""
import argparse
import asyncio
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

try:
    from numba import njit
except ImportError:  # pure-numpy fallback, same results, slower backtests
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

log = logging.getLogger("msle")
ROOT = Path(__file__).resolve().parent.parent
IST = ZoneInfo("Asia/Kolkata")

SESSION_OPEN_MIN = 9 * 60 + 15      # 09:15
DECAY_END_MIN = 15 * 60 + 15        # 15:15 — inventory reaches 0 here
SESSION_CLOSE_MIN = 15 * 60 + 30
RESET_WINDOW = (dtime(9, 0), dtime(9, 15))
INDIA_VIX_TOKEN = int(os.getenv("INDIA_VIX_TOKEN", 264969))

HOLD, MAKER, TAKER = 0, 1, 2
MODE_NAMES = ("HOLD", "MAKER", "TAKER")


def _env(name, default, cast=str):
    return cast(os.getenv(name, default))


@dataclass(frozen=True)
class Config:
    api_key: str = _env("KITE_API_KEY", "")
    token_file: str = _env("KITE_TOKEN_FILE", str(ROOT / "config" / "kite_access_token"))
    underlying: str = _env("UNDERLYING", "NIFTY")
    product: str = _env("KITE_PRODUCT", "MIS")
    algo_id: str = _env("KITE_ALGO_ID", "")              # SEBI retail-algo ID, if registered
    bar_seconds: int = _env("BAR_SECONDS", 60, int)       # 60 or 300
    horizon_bars: int = _env("HORIZON_BARS", 5, int)      # alpha horizon H
    gamma: float = _env("RISK_AVERSION", 50.0, float)
    capital: float = _env("CAPITAL", 5_000_000, float)
    max_lots: int = _env("MAX_LOTS", 10, int)
    var_limit: float = _env("VAR_LIMIT", 50_000, float)   # ₹, 95% VaR over H bars
    max_drawdown: float = _env("MAX_DRAWDOWN", 25_000, float)
    vix_halve: float = _env("VIX_HALVE", 18.0, float)
    passive_timeout_s: float = _env("PASSIVE_TIMEOUT_S", 7.0, float)
    freeze_qty: int = _env("FREEZE_QTY", 1800, int)       # NSE freeze limit (units) — verify per contract
    har_fit_bars: int = _env("HAR_FIT_BARS", 2000, int)
    kalman_q: float = _env("KALMAN_Q", 1e-4, float)       # beta random-walk var, as a fraction of R
    decay_kappa: float = _env("DECAY_KAPPA", 0.0, float)  # 1/min; 0 = linear (T-t)/T, >0 front-loads the unwind
    warmup_days: int = _env("WARMUP_DAYS", 10, int)
    wal_path: str = _env("WAL_PATH", str(ROOT / "data" / "msle_wal.duckdb"))
    calendar_path: str = _env("EVENT_CALENDAR", str(ROOT / "config" / "event_calendar.json"))
    webhook_url: str = _env("HALT_WEBHOOK_URL", "")


# ─────────────────────────────────────────────────────────────────────────────
# Indian F&O friction (₹). One leg = one executed order.
# ─────────────────────────────────────────────────────────────────────────────
TICK = 0.05
BROKERAGE_CAP = 20.0        # Zerodha: min(₹20, 0.03%)
BROKERAGE_PCT = 0.0003
GST = 0.18                  # on brokerage + exchange + SEBI fees
EXCH_PCT = 0.000019         # 0.0019% NSE futures transaction charge
SEBI_PCT = 0.000001         # ₹10 / crore
STT_SELL_PCT = 0.0002       # futures STT, sell leg only. ponytail: 0.02% since 1-Oct-2024, re-check after each Budget
STAMP_BUY_PCT = 0.00002     # stamp duty, buy leg only


@njit(cache=True)
def leg_cost(price, qty, is_sell, taker, spread):
    """All-in cost of one order of `qty` units. Taker adds half-spread + 1-tick slippage per unit."""
    notional = price * qty
    brk = min(BROKERAGE_CAP, BROKERAGE_PCT * notional)
    exch = EXCH_PCT * notional
    sebi = SEBI_PCT * notional
    cost = brk + exch + sebi + GST * (brk + exch + sebi)
    cost += STT_SELL_PCT * notional if is_sell else STAMP_BUY_PCT * notional
    if taker:
        cost += (0.5 * spread + TICK) * qty
    return cost


@njit(cache=True)
def round_trip_cost(price, qty, taker, spread):
    return leg_cost(price, qty, False, taker, spread) + leg_cost(price, qty, True, taker, spread)


@njit(cache=True)
def friction_gate(alpha, price, qty, spread, vol_ratio):
    """alpha: expected H-bar log return. Returns TAKER, MAKER or HOLD for a trade of `qty` units."""
    if qty <= 0 or not np.isfinite(alpha):
        return HOLD
    edge = abs(alpha) * price * qty
    if edge > round_trip_cost(price, qty, True, spread):
        return TAKER
    adverse = 0.5 * spread * max(1.0, vol_ratio) * qty
    if edge > round_trip_cost(price, qty, False, spread) + adverse:
        return MAKER
    return HOLD


# ─────────────────────────────────────────────────────────────────────────────
# Trade classification
# ─────────────────────────────────────────────────────────────────────────────
@njit(cache=True)
def lee_ready(px, bid, ask, quote_age_s, prev_px, last_dir):
    """+1 buyer-initiated, -1 seller-initiated. Quote rule on a fresh (≤1 s) snapshot,
    tick rule otherwise and at the mid; zero ticks inherit the last non-flat direction."""
    if quote_age_s <= 1.0 and bid > 0.0 and ask > bid:
        mid = 0.5 * (bid + ask)
        if px > mid:
            return 1
        if px < mid:
            return -1
    if px > prev_px:
        return 1
    if px < prev_px:
        return -1
    return last_dir


def bvc_delta(vol, ret, sigma):
    """Bulk-volume classification for bars without ticks (REST patches, backtest):
    vol * (2Φ(ret/σ) - 1), Φ via the tanh approximation (|err| < 1e-3)."""
    z = np.where(sigma > 0, ret / np.where(sigma > 0, sigma, 1.0), 0.0)
    phi = 0.5 * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))
    return vol * (2.0 * phi - 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Volatility: Garman-Klass bars → HAR(1, 5, 22)
# ─────────────────────────────────────────────────────────────────────────────
GK_K = 2.0 * math.log(2.0) - 1.0
HAR_DEFAULT = np.array([0.0, 0.4, 0.3, 0.3])


def garman_klass(o, h, l, c):
    return 0.5 * np.log(h / l) ** 2 - GK_K * np.log(c / o) ** 2


def _rmean(a, w):
    a = np.asarray(a, dtype=np.float64)
    out = np.full(len(a), np.nan)
    if len(a) >= w:
        cs = np.cumsum(np.insert(a, 0, 0.0))
        out[w - 1:] = (cs[w:] - cs[:-w]) / w
    return out


def _rstd(a, w):
    m = _rmean(a, w)
    return np.sqrt(np.maximum(_rmean(np.asarray(a, dtype=np.float64) ** 2, w) - m * m, 0.0))


def har_design(gk):
    """Rows [1, RV1, RV5, RV22]; row t uses bars ≤ t and forecasts bar t+1."""
    return np.column_stack([np.ones(len(gk)), gk, _rmean(gk, 5), _rmean(gk, 22)])


def har_fit(gk):
    X, y = har_design(gk)[:-1], np.asarray(gk[1:], dtype=np.float64)
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    if ok.sum() < 50:
        return HAR_DEFAULT.copy()
    return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]


def har_forecast(X, coef):
    """Per-bar variance forecast with positivity floor max(f, 0.25 * RV22)."""
    return np.maximum(X @ coef, 0.25 * X[:, 3])


# ─────────────────────────────────────────────────────────────────────────────
# Alpha: OU displacement + CVD → Kalman
# ─────────────────────────────────────────────────────────────────────────────
def ou_fit(d, day):
    """AR(1) on the VWAP displacement within each day → (b, stationary σ). Half-life = -ln2/ln b."""
    d, day = np.asarray(d, np.float64), np.asarray(day)
    same = day[1:] == day[:-1]
    x, y = d[:-1][same], d[1:][same]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 50:
        return 0.9, max(float(np.nanstd(d)) if len(d) else 0.0, 1e-4)
    b, a = np.polyfit(x, y, 1)
    b = min(max(b, 0.01), 0.999)
    sigma = float(np.std(y - a - b * x)) / math.sqrt(1.0 - b * b)
    return float(b), max(sigma, 1e-6)


def build_features(cvd, d, sigma_ou, w=22):
    cvd = np.asarray(cvd, np.float64)
    sd = _rstd(cvd, w)
    cvd_z = np.where(sd > 0, (cvd - _rmean(cvd, w)) / np.where(sd > 0, sd, 1.0), np.nan)
    return np.column_stack([cvd_z, np.asarray(d, np.float64) / sigma_ou])


@njit(cache=True)
def kalman_update(beta, P, x, y, q, r):
    """In-place step of y = x·beta + v, beta random walk (var q per coefficient), v ~ N(0, r)."""
    n = beta.shape[0]                 # explicit loops: numba's `@` would drag in scipy/BLAS
    Px = np.zeros(n)
    s, pred = r, 0.0
    for i in range(n):
        P[i, i] += q
    for i in range(n):
        for j in range(n):
            Px[i] += P[i, j] * x[j]
        s += x[i] * Px[i]
        pred += x[i] * beta[i]
    err = y - pred
    for i in range(n):
        beta[i] += Px[i] / s * err
        for j in range(n):
            P[i, j] -= Px[i] * Px[j] / s


@njit(cache=True)
def kalman_run(X, Xlag, y, ok, r, q_ratio, beta, P):
    """Sequential filter: update with (Xlag[t], y[t]) where ok, then alpha[t] = X[t]·beta."""
    alpha = np.empty(X.shape[0])
    for t in range(X.shape[0]):
        if ok[t]:
            kalman_update(beta, P, Xlag[t], y[t], q_ratio * r[t], r[t])
        a = 0.0
        for i in range(beta.shape[0]):
            a += X[t, i] * beta[i]
        alpha[t] = a
    return alpha


# ─────────────────────────────────────────────────────────────────────────────
# Inventory: mean-variance size with Almgren-Chriss / Cartea-Jaimungal decay to 15:15
# ─────────────────────────────────────────────────────────────────────────────
def frac_left(minute_of_day, kappa=0.0):
    """Almgren-Chriss trajectory sinh(κ(T-t)) / sinh(κT) on the 09:15 → 15:15 clock (t, T in minutes).
    κ → 0 is the linear (T-t)/T. Works on scalars and arrays."""
    T = DECAY_END_MIN - SESSION_OPEN_MIN
    tau = np.clip(DECAY_END_MIN - np.asarray(minute_of_day, np.float64), 0.0, T)
    if kappa <= 0:
        return tau / T
    return np.sinh(kappa * tau) / np.sinh(kappa * T)


@njit(cache=True)
def var_lots(var_limit, sigma2_h, price, lot):
    if sigma2_h <= 0 or price <= 0:
        return 0
    return int(var_limit / (1.645 * math.sqrt(sigma2_h) * price * lot))


@njit(cache=True)
def target_lots(alpha, sigma2_h, gamma, capital, price, lot, frac, max_lots):
    """q0 = alpha / (gamma sigma^2) (as a capital weight → lots), q*(t) = ⌊q0 · frac⌋ toward 0."""
    if frac <= 0 or sigma2_h <= 0 or not np.isfinite(alpha):
        return 0
    q0 = alpha / (gamma * sigma2_h) * capital / (price * lot)
    q0 = min(max(q0, -max_lots), max_lots)
    return int(q0 * frac)   # int() truncates toward zero, so the decay lands exactly on 0


# ─────────────────────────────────────────────────────────────────────────────
# Regime halts
# ─────────────────────────────────────────────────────────────────────────────
class RegimeDetector:
    """event_calendar.json: rbi_policy (halt until 11:00), budget / election / nse_holidays /
    special_sessions (halt all day) — lists of "YYYY-MM-DD"."""

    def __init__(self, path, vix_halve):
        cal = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        parse = lambda k: {date.fromisoformat(s) for s in cal.get(k, [])}
        self.rbi, self.vix_halve = parse("rbi_policy"), vix_halve
        self.full_halt = parse("budget") | parse("election") | parse("nse_holidays") | parse("special_sessions")

    def state(self, now, vix):
        """→ (halt_new_entries, var_multiplier, reason)"""
        if now.date() in self.full_halt:
            return True, 1.0, "budget/election day"
        if now.date() in self.rbi and now.time() < dtime(11, 0):
            return True, 1.0, "RBI policy day before 11:00"
        if vix > self.vix_halve:
            return False, 0.5, f"India VIX {vix:.2f}"
        return False, 1.0, ""


# ─────────────────────────────────────────────────────────────────────────────
# Pre-allocated ring buffers
# ─────────────────────────────────────────────────────────────────────────────
TICK_DTYPE = np.dtype([("ts", "f8"), ("px", "f8"), ("qty", "f8"), ("bid", "f8"), ("ask", "f8"), ("sign", "i1")])
BAR_DTYPE = np.dtype([("ts", "f8"), ("day", "i4"), ("o", "f8"), ("h", "f8"), ("l", "f8"), ("c", "f8"),
                      ("vol", "f8"), ("cvd", "f8"), ("vwap", "f8"), ("gk", "f8"), ("d", "f8"),
                      ("f0", "f8"), ("f1", "f8"), ("s2", "f8"), ("alpha", "f8")])


class Ring:
    def __init__(self, dtype, cap):
        self.a, self.cap, self.n = np.zeros(cap, dtype), cap, 0

    def push(self, row):
        self.a[self.n % self.cap] = row
        self.n += 1

    def tail(self, field, k):
        k = min(k, self.n)
        return self.a[field][np.arange(self.n - k, self.n) % self.cap]

    def at(self, back):
        """Record `back` bars before the newest (0 = newest). Writable view."""
        return self.a[(self.n - 1 - back) % self.cap]


# ─────────────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────────────
class Engine:
    def __init__(self, cfg: Config, wal, regime: RegimeDetector, inst: dict):
        self.cfg, self.wal, self.regime = cfg, wal, regime
        self.token, self.symbol = inst["instrument_token"], inst["tradingsymbol"]
        self.lot, self.tick = int(inst["lot_size"]), float(inst.get("tick_size") or TICK)
        self.ems = None
        self.ticks = Ring(TICK_DTYPE, 1 << 16)
        self.bars = Ring(BAR_DTYPE, 1 << 15)
        # book / classification state
        self.bid = self.ask = self.ltp = self.vix = 0.0
        self.quote_ts = 0.0
        self.prev_px, self.last_dir, self.prev_cum_vol = 0.0, 0, -1
        self.connected, self.ever_connected = False, False
        self._reset_bar()
        self.vwap_day, self.day_pv, self.day_v = 0, 0.0, 0.0
        # models
        self.har, self.ou_b, self.sigma_ou, self.fitted = HAR_DEFAULT.copy(), 0.9, 1e-3, False
        self.beta, self.P = np.zeros(2), np.eye(2) * 1e-7
        self.alpha, self.sigma2, self.vol_ratio = 0.0, 0.0, 1.0
        # position / risk (units, ₹)
        self.pos, self.cash, self.costs = 0, 0.0, 0.0
        self.open_units = 0                # carried from before today, marked at first tick
        self.hwm, self.day = 0.0, 0
        self.killed, self.halt_entries, self.halt_reason = False, False, ""
        self.locked = False                # LEASE_LOCK: position unknown → no orders at all

    # ── ticks (event-loop thread) ──────────────────────────────────────────
    def _reset_bar(self):
        self.b_o = self.b_h = self.b_l = self.b_c = 0.0
        self.b_vol = self.b_cvd = self.b_pv = 0.0
        self.b_n = 0

    def on_ticks(self, ticks):
        for t in ticks:
            if t["instrument_token"] == INDIA_VIX_TOKEN:
                self.vix = t["last_price"]
            elif t["instrument_token"] == self.token:
                self._on_tick(t)
        self._mark_to_market()

    def _on_tick(self, t):
        depth = t.get("depth")
        if depth and depth["buy"][0]["price"] > 0 and depth["sell"][0]["price"] > 0:
            self.bid, self.ask = depth["buy"][0]["price"], depth["sell"][0]["price"]
            ex = t.get("exchange_timestamp")
            self.quote_ts = ex.timestamp() if ex else time.time()
        px, cum = t["last_price"], t.get("volume_traded", 0)
        if self.ltp == 0.0 and self.open_units:
            self.cash -= self.open_units * px          # carried position marked at first print
        self.ltp = px
        if self.prev_cum_vol < 0 or cum < self.prev_cum_vol:   # first tick / new session
            self.prev_cum_vol, self.prev_px = cum, px
            return
        qty = cum - self.prev_cum_vol
        self.prev_cum_vol = cum
        if qty <= 0:
            return
        ltt = t.get("last_trade_time")
        trade_ts = ltt.timestamp() if ltt else time.time()
        sign = lee_ready(px, self.bid, self.ask, abs(trade_ts - self.quote_ts), self.prev_px, self.last_dir)
        if px != self.prev_px:
            self.last_dir = 1 if px > self.prev_px else -1
        self.prev_px = px
        self.ticks.push((trade_ts, px, qty, self.bid, self.ask, sign))
        if self.b_n == 0:
            self.b_o = self.b_h = self.b_l = px
        self.b_h, self.b_l, self.b_c = max(self.b_h, px), min(self.b_l, px), px
        self.b_vol += qty
        self.b_cvd += sign * qty
        self.b_pv += px * qty
        self.b_n += 1

    # ── bars ───────────────────────────────────────────────────────────────
    async def bar_clock(self):
        bs = self.cfg.bar_seconds
        while True:
            now = time.time()
            await asyncio.sleep((now // bs + 1) * bs - now)
            start = (time.time() // bs - 1) * bs
            if self.b_n:
                self._append_bar(start, self.b_o, self.b_h, self.b_l, self.b_c, self.b_vol, self.b_cvd, self.b_pv)
                self._reset_bar()
                await self.wal.set_hwm(self.day, self.hwm)
            await self.decide()

    def _append_bar(self, ts, o, h, l, c, vol, cvd, pv):
        day = int(datetime.fromtimestamp(ts, IST).strftime("%Y%m%d"))
        if day != self.vwap_day:
            self.vwap_day, self.day_pv, self.day_v = day, 0.0, 0.0
        self.day_pv += pv
        self.day_v += vol
        vwap = self.day_pv / self.day_v if self.day_v > 0 else c
        self.bars.push((ts, day, o, h, l, c, vol, cvd, vwap, garman_klass(o, h, l, c), math.log(c / vwap),
                        np.nan, np.nan, np.nan, np.nan))
        self._update_models()

    def _update_models(self):
        B, cfg, H = self.bars, self.cfg, self.cfg.horizon_bars
        if B.n % 250 == 0 or (not self.fitted and B.n >= 300):
            k = min(B.n, cfg.har_fit_bars)
            self.har = har_fit(B.tail("gk", k))
            self.ou_b, self.sigma_ou = ou_fit(B.tail("d", k), B.tail("day", k))
            self.fitted = True
            log.info("refit HAR=%s OU half-life=%.1f bars", np.round(self.har, 8), -math.log(2) / math.log(self.ou_b))
        gk = B.tail("gk", 22)
        if len(gk) < 22:
            return
        Xh = har_design(gk)[-1:]
        s2 = float(har_forecast(Xh, self.har)[0])
        x = build_features(B.tail("cvd", 22), B.tail("d", 22), self.sigma_ou)[-1]
        cur = B.at(0)
        cur["f0"], cur["f1"], cur["s2"] = x[0], x[1], s2
        self.sigma2 = s2
        self.vol_ratio = math.sqrt(gk[-1] / Xh[0, 3]) if Xh[0, 3] > 0 else 1.0
        if B.n > H:
            old = B.at(H)
            xl = np.array([old["f0"], old["f1"]])
            if old["day"] == cur["day"] and np.isfinite(xl).all() and old["s2"] > 0:
                r = H * old["s2"]
                kalman_update(self.beta, self.P, xl, math.log(cur["c"] / old["c"]), cfg.kalman_q * r, r)
        self.alpha = float(x @ self.beta) if np.isfinite(x).all() else 0.0
        cur["alpha"] = self.alpha

    async def backfill(self, kite, since_ts):
        """Patch missing closed bars from REST (startup warm-up, reconnects)."""
        last = self.bars.at(0)["ts"] if self.bars.n else 0.0
        frm = datetime.fromtimestamp(max(since_ts, last + 1), IST)
        to = datetime.now(IST)
        interval = "minute" if self.cfg.bar_seconds == 60 else f"{self.cfg.bar_seconds // 60}minute"
        rows = await asyncio.to_thread(kite.historical_data, self.token, frm, to, interval)
        cur_bar = time.time() // self.cfg.bar_seconds * self.cfg.bar_seconds
        added = 0
        for r in rows:
            ts = r["date"].timestamp()
            if ts <= last or ts >= cur_bar:
                continue
            prev_c = self.bars.at(0)["c"] if self.bars.n else r["open"]
            sigma = math.sqrt(self.sigma2) if self.sigma2 > 0 else 1e-4
            cvd = float(bvc_delta(r["volume"], math.log(r["close"] / prev_c), sigma))
            tp = (r["high"] + r["low"] + r["close"]) / 3.0
            self._append_bar(ts, r["open"], r["high"], r["low"], r["close"], r["volume"], cvd, tp * r["volume"])
            added += 1
        log.info("backfilled %d bars (%s → %s)", added, frm, to)

    # ── decisions ──────────────────────────────────────────────────────────
    def _blocked(self, now):
        halt, var_mult, reason = self.regime.state(now, self.vix)
        if reason and reason != self.halt_reason:
            log.warning("regime: %s", reason)
        self.halt_reason = reason
        return (halt or self.halt_entries or self.killed or not self.connected), var_mult

    def _spread(self):
        return self.ask - self.bid if self.bid > 0 and self.ask > self.bid else self.tick

    async def decide(self):
        now = datetime.now(IST)
        minute = now.hour * 60 + now.minute + now.second / 60.0
        if self.locked or self.ems is None or self.ems.busy or self.ltp <= 0 or not (SESSION_OPEN_MIN <= minute < SESSION_CLOSE_MIN):
            return
        fl = float(frac_left(minute, self.cfg.decay_kappa))
        blocked, var_mult = self._blocked(now)
        forced = self.killed or fl <= 0
        target = 0
        if not forced:
            s2h = self.cfg.horizon_bars * self.sigma2
            cap = min(self.cfg.max_lots, var_lots(self.cfg.var_limit * var_mult, s2h, self.ltp, self.lot))
            target = target_lots(self.alpha, s2h, self.cfg.gamma, self.cfg.capital, self.ltp, self.lot, fl, cap) * self.lot
        reducing = abs(target) < abs(self.pos) and target * self.pos >= 0
        if blocked and not reducing:
            if self.pos == 0:
                return
            target, reducing = 0, True       # halted: only flatten, never add or flip
        delta = target - self.pos
        if delta == 0:
            return
        if reducing:
            mode = TAKER if forced else MAKER
        else:
            mode = friction_gate(self.alpha, self.ltp, abs(delta), self._spread(), self.vol_ratio)
            if mode == HOLD:
                return
        log.info("decide pos=%d target=%d alpha=%.2e sigma2=%.2e mode=%s", self.pos, target, self.alpha,
                 self.sigma2, MODE_NAMES[mode])
        await self.ems.submit(delta, mode, self.alpha)

    def reevaluate(self, side, qty):
        """Passive-order timeout: re-run the gate on what is still unfilled."""
        sgn = 1 if side == "BUY" else -1
        if self.locked:
            return HOLD
        if sgn * self.pos < 0 or self.killed:        # risk-reducing: cross now
            return TAKER
        blocked, _ = self._blocked(datetime.now(IST))
        if blocked or sgn * self.alpha <= 0:
            return HOLD
        return friction_gate(self.alpha, self.ltp, qty, self._spread(), self.vol_ratio)

    # ── fills, P&L, drawdown kill ──────────────────────────────────────────
    def on_fill(self, side, qty, price):
        sgn = 1 if side == "BUY" else -1
        self.pos += sgn * qty
        self.cash -= sgn * qty * price
        self.costs += leg_cost(price, qty, side == "SELL", False, 0.0)

    def equity(self):
        return self.cash - self.costs + self.pos * self.ltp

    def _mark_to_market(self):
        if self.ltp <= 0:
            return
        eq = self.equity()
        if eq > self.hwm:
            self.hwm = eq
        elif not self.killed and self.hwm - eq > self.cfg.max_drawdown:
            self.killed = True
            asyncio.get_running_loop().create_task(
                self.kill("DRAWDOWN", f"drawdown {self.hwm - eq:,.0f} > {self.cfg.max_drawdown:,.0f}"))

    async def kill(self, key, reason):
        self.killed = True
        log.critical("KILL %s: %s", key, reason)
        await self.wal.set_kill(key, reason)
        if self.ems:
            await self.ems.cancel_all()      # EMS calls decide() once cancels settle → taker flatten

    async def restore_session(self):
        """Rebuild today's P&L and HWM from the WAL after a restart."""
        today = datetime.now(IST)
        self.day = int(today.strftime("%Y%m%d"))
        start = today.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        fills = await self.wal.fills_since(self.symbol, start)
        net_all = await self.wal.net_qty(self.symbol)
        for side, qty, price in fills:
            self.on_fill(side, qty, price)
        self.open_units = net_all - self.pos
        self.pos = net_all
        self.hwm = await self.wal.hwm(self.day) or 0.0
        log.info("restored pos=%d (carried %d) hwm=%.0f from %d fills", self.pos, self.open_units, self.hwm, len(fills))

    # ── connectivity ───────────────────────────────────────────────────────
    def on_connect(self, kite):
        self.connected = True
        if self.ever_connected:      # reconnect: patch the gap, then re-check the position
            asyncio.get_running_loop().create_task(self._resync(kite))
        self.ever_connected = True

    def on_disconnect(self, code, reason):
        self.connected = False
        log.warning("ticker closed %s %s — new entries blocked", code, reason)

    async def _resync(self, kite):
        try:
            await self.backfill(kite, time.time() - 86400)
            if not self.ems.busy and not await self.ems.reconcile(self.pos):
                self.locked = True           # reconcile() already wrote LEASE_LOCK + fired the webhook
                await self.ems.cancel_all()
        except Exception:
            log.exception("resync failed — blocking entries")
            self.halt_entries = True


# ─────────────────────────────────────────────────────────────────────────────
# Wiring
# ─────────────────────────────────────────────────────────────────────────────
def resolve_future(kite, underlying):
    """Nearest-expiry future, skipping the contract that expires today."""
    today = datetime.now(IST).date()
    futs = [i for i in kite.instruments("NFO")
            if i["name"] == underlying and i["instrument_type"] == "FUT" and i["expiry"] > today]
    return min(futs, key=lambda i: i["expiry"])


def start_ticker(cfg, kite, engine, token, loop):
    from kiteconnect import KiteTicker
    kws = KiteTicker(cfg.api_key, token)

    def on_connect(ws, _):
        ws.subscribe([engine.token, INDIA_VIX_TOKEN])
        ws.set_mode(ws.MODE_FULL, [engine.token])
        ws.set_mode(ws.MODE_LTP, [INDIA_VIX_TOKEN])
        loop.call_soon_threadsafe(engine.on_connect, kite)

    kws.on_ticks = lambda ws, ticks: loop.call_soon_threadsafe(engine.on_ticks, ticks)
    kws.on_connect = on_connect
    kws.on_close = lambda ws, code, reason: loop.call_soon_threadsafe(engine.on_disconnect, code, reason)
    kws.connect(threaded=True)
    return kws


async def token_watch(cfg, kite, engine, holder, loop):
    """Pick up a fresh access token (daily ~06:00 IST expiry / manual re-login) and restart the ticker."""
    path = Path(cfg.token_file)
    mtime = path.stat().st_mtime
    while True:
        await asyncio.sleep(30)
        m = path.stat().st_mtime
        if m == mtime:
            continue
        mtime = m
        token = path.read_text().strip()
        kite.set_access_token(token)
        holder[0].close()
        holder[0] = start_ticker(cfg, kite, engine, token, loop)
        engine.halt_entries = False
        log.warning("access token reloaded, ticker restarted")


async def amain(cfg: Config, args):
    from ems import EMS
    from wal import WAL

    wal = WAL(cfg.wal_path)
    kills = await wal.active_kills()

    if args.reset_kill:
        now = datetime.now(IST).time()
        if not (RESET_WINDOW[0] <= now < RESET_WINDOW[1]):
            sys.exit(f"kill reset only allowed 09:00–09:15 IST (now {now:%H:%M})")
        for k in kills:
            await wal.clear_kill(k)
        print(f"cleared kills: {list(kills) or 'none'}")
        return
    if "LEASE_LOCK" in kills:
        sys.exit(f"LEASE_LOCK active ({kills['LEASE_LOCK']}); reconcile by hand, then --reset-kill")

    from kiteconnect import KiteConnect
    token = Path(cfg.token_file).read_text().strip()
    kite = KiteConnect(api_key=cfg.api_key)
    kite.set_access_token(token)

    inst = await asyncio.to_thread(resolve_future, kite, cfg.underlying)
    engine = Engine(cfg, wal, RegimeDetector(cfg.calendar_path, cfg.vix_halve), inst)
    engine.ems = ems = EMS(kite, wal, engine, cfg)
    if kills:
        engine.killed = True
        log.critical("starting in flatten-only mode, active kills: %s", kills)
    log.info("instrument %s lot=%d tick=%.2f", engine.symbol, engine.lot, engine.tick)

    await ems.cancel_open_orders()
    if not await ems.reconcile(await wal.net_qty(engine.symbol)):
        sys.exit("hard halt: broker/WAL position mismatch after 14 s (LEASE_LOCK set)")
    await engine.restore_session()
    await engine.backfill(kite, time.time() - cfg.warmup_days * 86400)

    loop = asyncio.get_running_loop()
    holder = [start_ticker(cfg, kite, engine, token, loop)]
    await asyncio.gather(engine.bar_clock(), ems.poll_loop(), token_watch(cfg, kite, engine, holder, loop))


# ─────────────────────────────────────────────────────────────────────────────
# Self-check
# ─────────────────────────────────────────────────────────────────────────────
def selftest():
    # Lee-Ready
    assert lee_ready(100.10, 100.0, 100.10, 0.2, 100.0, -1) == 1        # quote rule: above mid
    assert lee_ready(100.05, 100.0, 100.10, 0.2, 100.10, 1) == -1       # at mid → tick rule (downtick)
    assert lee_ready(100.05, 100.0, 100.10, 0.2, 100.05, -1) == -1      # at mid, zero tick → last dir
    assert lee_ready(100.10, 100.0, 100.10, 1.5, 100.15, 1) == -1       # stale quote → tick rule
    # Garman-Klass / HAR floor
    assert garman_klass(100.0, 100.0, 100.0, 100.0) == 0.0
    assert abs(garman_klass(100, 101, 99, 100) - 0.5 * math.log(101 / 99) ** 2) < 1e-15
    X = har_design(np.full(30, 1e-6))[-1:]
    assert math.isclose(har_forecast(X, np.array([-1.0, 0, 0, 0]))[0], 0.25e-6)
    # friction: 1 lot NIFTY @ 25,000, 65 units
    p, q = 25_000.0, 65
    maker, taker = round_trip_cost(p, q, False, 0.1), round_trip_cost(p, q, True, 0.1)
    assert 470 < maker < 490, maker                     # STT ₹325 dominates
    assert abs(taker - maker - (0.1 + 2 * TICK) * q) < 1e-9
    assert friction_gate(1e-5, p, q, 0.1, 1.0) == HOLD
    assert friction_gate(3.0e-4, p, q, 0.1, 1.0) == MAKER   # ₹487.5 edge
    assert friction_gate(5e-4, p, q, 0.1, 1.0) == TAKER
    # sizing decays to exactly 0 at 15:15 and is sign-symmetric
    assert target_lots(1e-3, 1e-6, 50, 5e6, p, q, float(frac_left(DECAY_END_MIN)), 10) == 0
    assert target_lots(1e-3, 1e-6, 50, 5e6, p, q, 1.0, 10) == 10
    assert target_lots(-1e-3, 1e-6, 50, 5e6, p, q, 0.45, 10) == -4
    assert frac_left(SESSION_OPEN_MIN, 0.02) == 1.0 and frac_left(DECAY_END_MIN, 0.02) == 0.0
    assert frac_left(12 * 60 + 15, 0.02) < frac_left(12 * 60 + 15) == 0.5   # sinh front-loads the unwind
    # Kalman recovers a known beta
    rng = np.random.default_rng(0)
    Xs = rng.standard_normal((20_000, 2))
    true = np.array([2e-4, -1e-4])
    y = Xs @ true + 3e-4 * rng.standard_normal(20_000)
    beta, P = np.zeros(2), np.eye(2) * 1e-7
    kalman_run(Xs, Xs, y, np.ones(20_000, np.bool_), np.full(20_000, 9e-8), 1e-6, beta, P)   # small q: near-static beta
    assert np.allclose(beta, true, atol=2e-5), beta
    # OU fit on a simulated AR(1)
    d = np.zeros(5000)
    for i in range(1, 5000):
        d[i] = 0.9 * d[i - 1] + 1e-3 * rng.standard_normal()
    b, s = ou_fit(d, np.zeros(5000, int))
    assert abs(b - 0.9) < 0.02 and abs(s - 1e-3 / math.sqrt(0.19)) < 2e-4
    # ring wrap
    r = Ring(BAR_DTYPE, 4)
    for i in range(6):
        r.push((i,) + (0,) * 14)
    assert list(r.tail("ts", 3)) == [3, 4, 5] and r.at(0)["ts"] == 5
    print("engine selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset-kill", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.selftest:
        selftest()
    else:
        import uvloop
        uvloop.run(amain(Config(), args))
