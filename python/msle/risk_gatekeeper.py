"""Deterministic Risk Gatekeeper: the only path from an OrderIntent to the executor.

Every method takes `now` (an aware datetime) instead of reading a clock, so tests can put the
system at any instant. The app calls on_tick() and supervise() on every tick (or at least
once a second) and submit() for each intent.

Gates, in order: 1 state · 2 session/rollover · 3 drawdown · 4 tilt · 5 spread · 6 sizing.
Drawdown is prop-firm style: the daily baseline is max(balance, equity) at the trading-day
reset (default 17:00 New York = 00:00 UTC+2/+3 platform time); floating PnL always counts.
"""
import math
import statistics
from collections import deque
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from . import broker as m
from .config import RiskLimits, Session
from .executor import Executor
from .journal import Journal
from .models import Decision, Fill, OrderIntent, State, Tick


def _at(now: datetime, tz: ZoneInfo, t: time) -> datetime:
    """The instant `t` falls on, on now's calendar date in `tz`."""
    return datetime.combine(now.astimezone(tz).date(), t, tz)


def day_start(now: datetime, tz: ZoneInfo, t: time) -> datetime:
    """Instant of the most recent trading-day reset at or before now."""
    r = _at(now, tz, t)
    return r if r <= now else datetime.combine(r.date() - timedelta(days=1), t, tz)


def in_session(now: datetime, s: Session) -> bool:
    local = now.astimezone(s.tz)
    return local.weekday() in s.weekdays and any(a <= local.time() < b for a, b in s.windows)


def in_rollover(now: datetime, s: Session) -> bool:
    r = _at(now, s.rollover_tz, s.rollover_time)
    before, after = timedelta(minutes=s.rollover_before_min), timedelta(minutes=s.rollover_after_min)
    return any(c - before <= now < c + after for c in (r - timedelta(days=1), r, r + timedelta(days=1)))


def flat_required(now: datetime, s: Session) -> bool:
    """True outside [first session open, hard flatten] on a trading weekday. Covers EOD, weekends,
    and a restart after the cutoff with a position still open."""
    local = now.astimezone(s.tz)
    if local.weekday() not in s.weekdays:
        return True
    return not (_at(now, s.tz, s.windows[0][0]) <= now < _at(now, s.flatten_tz, s.flatten_time))


class RiskGatekeeper:
    def __init__(self, broker: m.Broker, executor: Executor, journal: Journal, limits: RiskLimits, session: Session):
        self.b, self.ex, self.j, self.L, self.S = broker, executor, journal, limits, session
        self.state = State.INIT
        self.spreads: deque[tuple[datetime, float]] = deque()
        p = journal.load_state()
        self.day: str | None = p.get("day")              # ISO instant of the current day's reset
        self.baseline: float | None = p.get("baseline")
        self.consec: int = p.get("consec", 0)
        self.daily_lock: str | None = p.get("daily_lock")  # == self.day while locked
        self.kill_reason: str | None = p.get("kill_reason")
        self.tickets: set[int] = set(p.get("tickets", []))
        self._saved: dict = {}

    # ---- derived limits ------------------------------------------------------------------
    @property
    def daily_floor(self) -> float:
        return self.baseline * (1 - self.L.daily_loss_pct / 100)

    @property
    def overall_floor(self) -> float:
        return self.L.initial_balance * (1 - self.L.overall_loss_pct / 100)

    @property
    def floor(self) -> float:
        return max(self.daily_floor, self.overall_floor)

    def _positions(self):
        return self.b.positions_get(symbol=self.L.symbol) or ()

    # ---- lifecycle -----------------------------------------------------------------------
    def start(self, now: datetime):
        """INIT: adopt positions left by a crash, then settle into a resting state."""
        adopted = {p.ticket for p in self._positions()} - self.tickets
        if adopted:
            self.j.log(now, "reconcile", adopted=sorted(adopted))
        self.supervise(now)

    def kill(self, reason: str, now: datetime):
        if not self.kill_reason:
            self.kill_reason = reason
            self.j.log(now, "kill", reason=reason)
        self.supervise(now)

    def reset_kill(self, now: datetime):
        """Manual only, never automatic. (Phase 3 exposes it as a CLI flag with the engine stopped.)"""
        self.j.log(now, "kill_reset", reason=self.kill_reason)
        self.kill_reason = None
        self._save()

    def on_tick(self, tick: Tick):
        self.spreads.append((tick.ts, tick.ask - tick.bid))
        cutoff = tick.ts - timedelta(seconds=self.L.spread_window_s)
        while self.spreads and self.spreads[0][0] < cutoff:
            self.spreads.popleft()

    def supervise(self, now: datetime) -> State:
        self._roll_day(now)
        self._track_closes(now)
        eq = self.b.account_info().equity
        if eq <= self.overall_floor and not self.kill_reason:
            self.kill_reason = f"overall floor {self.overall_floor:.2f} breached, equity {eq:.2f}"
            self.j.log(now, "kill", reason=self.kill_reason)
        if eq <= self.daily_floor and self.daily_lock != self.day:
            self._lock(now, f"daily floor {self.daily_floor:.2f} breached, equity {eq:.2f}")

        flat = self.kill_reason or self.daily_lock == self.day or flat_required(now, self.S)
        if flat and (self._positions() or self.b.orders_get(symbol=self.L.symbol)):
            self._set(State.FLATTENING, now)
            self.ex.flatten_all(now)
            self._track_closes(now)
            if self._positions():
                self._save()
                return self.state         # still FLATTENING; next call retries

        if self.kill_reason:
            s = State.KILLED
        elif self.daily_lock == self.day:
            s = State.LOCKED_DD
        elif self._positions():
            s = State.IN_POSITION
        elif in_session(now, self.S) and not in_rollover(now, self.S):
            s = State.ARMED
        else:
            s = State.SLEEP
        self._set(s, now)
        self._save()
        return s

    def submit(self, it: OrderIntent, now: datetime) -> tuple[Decision, Fill | None]:
        d = self.check(it, now)
        self.j.log(now, "decision", intent=it.id, strategy=it.strategy, approved=d.approved,
                   gate=d.gate, reason=d.reason, volume=d.volume)
        if not d.approved:
            return d, None
        fill = self.ex.send(it, d.volume, now)
        if fill:
            self.tickets.add(fill.ticket)
            self._set(State.IN_POSITION, now)
            self._save()
        return d, fill

    # ---- the six gates -------------------------------------------------------------------
    def check(self, it: OrderIntent, now: datetime) -> Decision:
        def rej(gate, why):
            return Decision(it.id, False, gate, why)

        L = self.L
        # 1 state
        if self.kill_reason:
            return rej("state", f"killed: {self.kill_reason}")
        if self.state != State.ARMED:
            return rej("state", f"engine is {self.state}")
        if (now - it.ts).total_seconds() > L.max_intent_age_s:
            return rej("state", f"stale intent ({(now - it.ts).total_seconds():.1f}s old)")
        if it.side not in (1, -1) or min(it.sl_distance, it.tp_distance, it.atr) <= 0:
            return rej("state", "malformed intent")
        # 2 session
        if not in_session(now, self.S):
            return rej("session", "outside session windows")
        if in_rollover(now, self.S):
            return rej("session", "rollover blackout")
        # 3 drawdown
        eq = self.b.account_info().equity
        if eq <= self.floor:
            return rej("drawdown", f"equity {eq:.2f} at or below floor {self.floor:.2f}")
        # 4 tilt
        if self.consec >= L.max_consecutive_losses:
            return rej("tilt", f"{self.consec} consecutive losses")
        # 5 spread
        info, tick = self.b.symbol_info(L.symbol), self.b.symbol_info_tick(L.symbol)
        spread = tick.ask - tick.bid
        if spread / info.point > L.max_spread_points:
            return rej("spread", f"spread {spread / info.point:.0f} pts > max {L.max_spread_points:.0f}")
        if len(self.spreads) < L.spread_min_samples:
            return rej("spread", f"warming up ({len(self.spreads)}/{L.spread_min_samples} samples)")
        med = statistics.median(s for _, s in self.spreads)
        if spread > L.spread_median_mult * med:
            return rej("spread", f"spread {spread:.2f} > {L.spread_median_mult} x median {med:.2f}")
        # 6 sizing
        if self._positions() or self.b.orders_get(symbol=L.symbol):
            return rej("sizing", "position or order already open")
        if not (L.sl_atr_min * it.atr <= it.sl_distance <= L.sl_atr_max * it.atr):
            return rej("sizing", f"stop {it.sl_distance / it.atr:.2f} ATR outside [{L.sl_atr_min}, {L.sl_atr_max}]")
        if it.sl_distance < info.trade_stops_level * info.point:
            return rej("sizing", "stop inside broker stops level")
        risk_pct = L.risk_per_trade_pct
        if L.kelly_fraction > 0 and it.prob is not None:
            f = it.prob - (1 - it.prob) / (it.tp_distance / it.sl_distance)
            if f <= 0:
                return rej("sizing", f"no edge: Kelly f* = {f:.3f} at p = {it.prob:.2f}")
            risk_pct = min(risk_pct, L.kelly_fraction * f * 100)
        loss_per_lot = it.sl_distance / info.trade_tick_size * info.trade_tick_value
        by_risk = eq * risk_pct / 100 / (loss_per_lot + L.commission_per_lot)
        by_headroom = (eq - self.floor) / (loss_per_lot * L.sl_slippage_mult + L.commission_per_lot)
        step = info.volume_step
        vol = min(math.floor(min(by_risk, by_headroom) / step + 1e-9) * step, L.max_volume, info.volume_max)
        vol = round(vol, 8)
        if vol < info.volume_min:
            return rej("sizing", f"size {vol} below broker minimum {info.volume_min}")
        return Decision(it.id, True, "ok", f"risk {risk_pct:.3f}%", vol)

    # ---- internals -----------------------------------------------------------------------
    def _roll_day(self, now: datetime):
        start = day_start(now, self.L.day_reset_tz, self.L.day_reset_time)
        if self.day == start.isoformat():
            return
        a = self.b.account_info()
        self.day, self.baseline, self.consec = start.isoformat(), max(a.balance, a.equity), 0
        late = (now - start).total_seconds()
        self.j.log(now, "day_reset", day=self.day, baseline=self.baseline, balance=a.balance, equity=a.equity,
                   exact=late <= 120, late_s=late)
        # ponytail: a baseline taken late (engine down at reset) is only approximate; the firm's is authoritative.

    def _track_closes(self, now: datetime):
        live = {p.ticket for p in self._positions()}
        for t in sorted(self.tickets - live):
            pnl = sum(d.profit + d.commission + d.swap + getattr(d, "fee", 0.0)
                      for d in self.b.history_deals_get(position=t) or ())
            self.consec = self.consec + 1 if pnl < 0 else 0
            self.j.log(now, "closed", ticket=t, pnl=pnl, consec_losses=self.consec)
            if self.consec >= self.L.max_consecutive_losses and self.daily_lock != self.day:
                self._lock(now, f"{self.consec} consecutive losses")
        self.tickets = live                            # also adopts anything new on the symbol

    def _lock(self, now: datetime, reason: str):
        self.daily_lock = self.day
        self.j.log(now, "lock", reason=reason, day=self.day)

    def _set(self, s: State, now: datetime):
        if s != self.state:
            self.j.log(now, "state", frm=self.state, to=s)
            self.state = s

    def _save(self):
        st = {"day": self.day, "baseline": self.baseline, "consec": self.consec, "daily_lock": self.daily_lock,
              "kill_reason": self.kill_reason, "tickets": sorted(self.tickets)}
        if st != self._saved:
            self.j.save_state(st)
            self._saved = st
