"""Live engine: one asyncio process. Ticks → bars → strategy → RiskGatekeeper → executor.

    python -m msle.engine --broker mock            # Mac: random-walk MockMT5, no money anywhere
    python -m msle.engine --broker mt5             # Windows VPS: the MetaTrader5 module (Phase 3)

Strategy-agnostic: a strategy is any object with `name` and `on_bar(bars, now) -> OrderIntent | None`,
called once per closed bar with the bar history as numpy arrays (ts, o, h, l, c, spread, volume; mid
prices, bar open time in epoch seconds). Every intent goes through the gatekeeper, which journals it.
`Engine.step(now)` does one synchronous pass (testable with an injected clock); `Engine.run()` loops it
every `poll_s` next to a Telegram task (/status, /kill) and forwards journal events to Telegram.
There is no reset over Telegram: kills and daily locks are reset with `python -m msle.cli` while the
engine is stopped.
"""
import argparse
import asyncio
import os
import random
import sys
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import CONFIG_DIR, load_risk, load_session
from .executor import Executor
from .journal import Journal
from .models import OrderIntent, State, Tick
from .news import NewsCalendar, load_news
from .risk_gatekeeper import RiskGatekeeper

FORWARD = {"fill", "closed", "lock", "kill", "kill_reset", "daily_lock_reset", "reconcile", "exec_error", "day_reset",
           "engine_error", "pause", "resume"}
OPERATOR = "operator"      # journal event kind the dashboard writes for a running engine: {"action": kill|pause|resume}
ALERT_STATES = {State.KILLED, State.LOCKED_DD, State.FLATTENING}
HEARTBEAT_S = 5.0


class Strategy(Protocol):
    name: str

    def on_bar(self, bars: dict, now: datetime) -> OrderIntent | None: ...


class NullStrategy:
    """Never trades. The default until a strategy clears the Monte Carlo gate."""
    name = "none"

    def on_bar(self, bars, now):
        return None


class BarBuilder:
    """Mid-price bars from ticks. A bar closes on the first tick of the next bar, or when the clock
    passes its end (roll)."""

    def __init__(self, tf_min: int = 5, maxlen: int = 8000):
        self.tf = tf_min * 60
        self.closed: deque[tuple] = deque(maxlen=maxlen)     # (ts, o, h, l, c, spread_mean, ticks)
        self.cur: list | None = None

    def seed(self, bars: dict):
        for row in zip(*(bars[k] for k in ("ts", "o", "h", "l", "c", "spread", "volume"))):
            self.closed.append(tuple(float(x) for x in row))

    def update(self, t: Tick) -> int:
        ts, mid = int(t.ts.timestamp()), (t.bid + t.ask) / 2
        start = ts // self.tf * self.tf
        n = 0
        if self.cur and start != self.cur[0]:
            n = self._close()
        if not self.cur:
            self.cur = [start, mid, mid, mid, mid, 0.0, 0]
        c = self.cur
        c[2], c[3], c[4] = max(c[2], mid), min(c[3], mid), mid
        c[5] += t.ask - t.bid
        c[6] += 1
        return n

    def roll(self, now: datetime) -> int:
        return self._close() if self.cur and now.timestamp() >= self.cur[0] + self.tf else 0

    def _close(self) -> int:
        ts, o, h, l, c, ssum, n = self.cur
        self.closed.append((float(ts), o, h, l, c, ssum / max(n, 1), float(n)))
        self.cur = None
        return 1

    def arrays(self) -> dict:
        a = np.array(self.closed, dtype=np.float64).reshape(-1, 7)
        out = {k: a[:, i] for i, k in enumerate(("ts", "o", "h", "l", "c", "spread", "volume"))}
        out["ts"] = out["ts"].astype(np.int64)
        return out


class Engine:
    def __init__(self, broker, gk: RiskGatekeeper, journal: Journal, strategy: Strategy | None = None,
                 tf_min: int = 5, telegram=None, wall=time.time):
        self.b, self.gk, self.j = broker, gk, journal
        self.strategy = strategy or NullStrategy()
        self.bars = BarBuilder(tf_min)
        self.tg = telegram
        self.wall = wall
        self.outbox: list[str] = []
        self.last_tick: Tick | None = None
        self._msc = None
        # forward only what is logged from now on
        self._row = self.j.db.execute("SELECT COALESCE(MAX(rowid), 0) FROM events").fetchone()[0]
        self._beat = 0.0
        self._state = None

    # ---- one pass ------------------------------------------------------------------------
    def start(self, now: datetime):
        self.gk.start(now)
        self.j.log(now, "engine_start", strategy=self.strategy.name, state=self.gk.state, pid=os.getpid())
        self.outbox.append(f"MSLE engine started: strategy {self.strategy.name}, state {self.gk.state}")
        self._state = self.gk.state
        self._heartbeat(force=True)

    def step(self, now: datetime) -> State:
        closed = 0
        t = self.b.symbol_info_tick(self.gk.L.symbol)
        if t is not None and t.time_msc != self._msc:
            self._msc = t.time_msc
            tick = Tick(datetime.fromtimestamp(t.time_msc / 1000, UTC), t.bid, t.ask)
            self.last_tick = tick
            self.gk.on_tick(tick)
            closed += self.bars.update(tick)
        closed += self.bars.roll(now)
        state = self.gk.supervise(now)
        if closed:
            intent = self.strategy.on_bar(self.bars.arrays(), now)
            if intent is not None:
                self.gk.submit(intent, now)
                state = self.gk.state
        if state != self._state:
            if state in ALERT_STATES:
                self.outbox.append(f"STATE {self._state} -> {state}" + (f": {self.gk.kill_reason}" if
                                                                          state == State.KILLED else ""))
            self._state = state
        self._forward()
        self._heartbeat()
        return state

    # ---- commands and status -------------------------------------------------------------
    def status_text(self, now: datetime) -> str:
        gk, a = self.gk, self.b.account_info()
        lines = [f"state {gk.state}  strategy {self.strategy.name}",
                 f"equity {a.equity:,.2f}  balance {a.balance:,.2f}"]
        if gk.baseline is not None:
            lines.append(f"day baseline {gk.baseline:,.2f}  daily floor {gk.daily_floor:,.2f}  "
                         f"overall floor {gk.overall_floor:,.2f}  headroom {a.equity - gk.floor:,.2f}")
        lines.append(f"loss streak {gk.consec}/{gk.L.max_consecutive_losses}"
                     + ("  DAILY LOCK" if gk.daily_lock and gk.daily_lock == gk.day else "")
                     + (f"  KILLED: {gk.kill_reason}" if gk.kill_reason else ""))
        for p in self.b.positions_get(symbol=gk.L.symbol) or ():
            lines.append(f"position {'BUY' if p.type == 0 else 'SELL'} {p.volume} @ {p.price_open} "
                         f"sl {p.sl} tp {p.tp} pnl {p.profit:,.2f}")
        if self.last_tick:
            age = (now - self.last_tick.ts).total_seconds()
            lines.append(f"last tick {age:.0f}s ago  bid {self.last_tick.bid}  spread "
                         f"{self.last_tick.ask - self.last_tick.bid:.2f}")
        if gk.news is not None:
            nxt = gk.news.next_event(now)
            why = gk.news.blocked(now)
            lines.append(f"news: {why or 'clear'}" + (f"; next {nxt[1]} {nxt[0]:%a %H:%M} UTC" if nxt else ""))
        return "\n".join(lines)

    def handle(self, text: str, now: datetime) -> str:
        cmd, _, arg = text.partition(" ")
        cmd = cmd.split("@")[0].lower()
        if cmd == "/status":
            return self.status_text(now)
        if cmd == "/kill":
            self.gk.kill(f"telegram /kill: {arg.strip() or 'no reason given'}", now)
            self._forward()
            return f"KILLED. State {self.gk.state}. Reset only with `python -m msle.cli reset-kill` on the VPS."
        return "commands: /status, /kill <reason>"

    # ---- internals -----------------------------------------------------------------------
    def _forward(self):
        self._row, evs = self.j.tail(self._row)
        for e in evs:
            if e["kind"] == OPERATOR:
                self._operator(e)
            elif e["kind"] in FORWARD:
                self.outbox.append(_fmt(e))

    def _operator(self, e: dict):
        """Local dashboard commands (msle.dashboard). Kill and pause only: resets stay in msle.cli."""
        now = datetime.now(UTC)
        why = f"dashboard: {e.get('reason') or 'no reason given'}"
        if e.get("action") == "kill":
            self.gk.kill(why, now)
        elif e.get("action") == "pause":
            self.gk.pause(why, now)
        elif e.get("action") == "resume":
            self.gk.pause(None, now)
        self._forward()

    def snapshot(self) -> dict:
        """What the dashboard shows: account, floors, positions, last tick (saved with the heartbeat)."""
        gk, a = self.gk, self.b.account_info()
        snap = {"state": str(gk.state), "strategy": self.strategy.name, "symbol": gk.L.symbol,
                "equity": a.equity, "balance": a.balance, "baseline": gk.baseline, "initial_balance": gk.L.initial_balance,
                "daily_floor": gk.daily_floor if gk.baseline is not None else None, "overall_floor": gk.overall_floor,
                "consec": gk.consec, "max_consec": gk.L.max_consecutive_losses,
                "positions": [{"ticket": p.ticket, "side": "BUY" if p.type == 0 else "SELL", "volume": p.volume,
                               "price_open": p.price_open, "sl": p.sl, "tp": p.tp, "profit": p.profit}
                              for p in self.b.positions_get(symbol=gk.L.symbol) or ()]}
        if self.last_tick:
            snap["tick"] = {"ts": self.last_tick.ts.isoformat(), "bid": self.last_tick.bid, "ask": self.last_tick.ask}
        return snap

    def _heartbeat(self, force=False):
        w = self.wall()
        if force or w - self._beat >= HEARTBEAT_S:
            self._beat = w
            st = {"engine_heartbeat": w, "engine_pid": os.getpid(), "engine_broker": type(self.b).__name__}
            try:
                st["engine_snapshot"] = self.snapshot()
            except Exception as e:                              # a heartbeat never fails on the snapshot
                st["engine_snapshot"] = {"error": f"{type(e).__name__}: {e}"}
            self.j.save_state(st)

    async def run(self, stop: asyncio.Event, poll_s: float = 0.25, clock=lambda: datetime.now(UTC), market=None):
        """Loop step() every poll_s until `stop` is set. `market(now)` (mock only) moves the price first."""
        self.start(clock())
        tasks = [asyncio.create_task(self._telegram_loop(stop, clock))] if self.tg else []
        last_err = 0.0
        try:
            while not stop.is_set():
                now = clock()
                try:
                    if market:
                        market(now)
                    self.step(now)
                except Exception as e:                          # keep supervising; say so, at most once a minute
                    self.j.log(now, "engine_error", error=f"{type(e).__name__}: {e}")
                    if self.wall() - last_err > 60:
                        last_err = self.wall()
                        self._forward()
                if self.tg and self.outbox:
                    msgs, self.outbox = self.outbox, []
                    for msg in msgs:
                        await asyncio.to_thread(self.tg.send, msg)
                try:
                    await asyncio.wait_for(stop.wait(), poll_s)
                except TimeoutError:
                    pass
        finally:
            for t in tasks:
                t.cancel()
            self.j.log(clock(), "engine_stop", state=self.gk.state)
            self.j.save_state({"engine_heartbeat": 0.0})
            if self.tg:
                await asyncio.to_thread(self.tg.send, f"MSLE engine stopped, state {self.gk.state} "
                                                      "(open positions keep their server-side SL/TP)")

    async def _telegram_loop(self, stop: asyncio.Event, clock, wait_s: int = 25):
        while not stop.is_set():
            for text in await asyncio.to_thread(self.tg.commands, wait_s):
                reply = self.handle(text, clock())
                await asyncio.to_thread(self.tg.send, reply)


def _fmt(e: dict) -> str:
    k = e["kind"]
    if k == "fill":
        return (f"FILL {'BUY' if e['side'] > 0 else 'SELL'} {e['volume']} @ {e['fill_price']} "
                f"(slippage {e['slippage']:+.2f}) sl {e['sl']} tp {e['tp']}")
    if k == "closed":
        return f"CLOSED ticket {e['ticket']} pnl {e['pnl']:+,.2f} (loss streak {e['consec_losses']})"
    if k in ("lock", "kill"):
        return f"{k.upper()}: {e['reason']}"
    rest = {x: y for x, y in e.items() if x not in ("ts", "kind")}
    return f"{k}: {rest}"


# ---- process entry point -------------------------------------------------------------------
def load_env(path: Path = Path(".env")):
    """KEY=VALUE lines into os.environ (existing variables win). No dependency, no shell expansion."""
    if path.exists():
        for line in path.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k and not k.startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def connect_mt5(symbol: str):
    """The MetaTrader5 module is the broker (Windows only). ponytail: untested until the VPS; Phase 3."""
    import MetaTrader5 as mt5                                    # noqa: PLC0415
    if not mt5.initialize(login=int(os.environ["MT5_LOGIN"]), password=os.environ["MT5_PASSWORD"],
                          server=os.environ["MT5_SERVER"]):
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()}")
    if not mt5.symbol_select(symbol, True):
        raise SystemExit(f"MT5 cannot select {symbol}")
    return mt5


def random_walk(mock, start: float = 2650.0, vol: float = 0.15, spread=(0.15, 0.30)):
    px = [start]

    def market(now: datetime):
        px[0] += random.gauss(0, vol)
        mock.set_tick(round(px[0], 2), round(px[0] + random.uniform(*spread), 2), now)
    return market


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--broker", choices=("mock", "mt5"), default="mock")
    ap.add_argument("--journal", default=None, help="SQLite path (default: $MSLE_JOURNAL or data/msle.sqlite)")
    ap.add_argument("--news", type=Path, default=CONFIG_DIR / "news_blackout.json")
    ap.add_argument("--tf", type=int, default=5, help="bar minutes")
    ap.add_argument("--poll", type=float, default=0.25, help="seconds between passes")
    ap.add_argument("--no-telegram", action="store_true")
    args = ap.parse_args(argv)
    from .copilot import load_profile                              # noqa: PLC0415
    if args.broker == "mt5" and load_profile().execution_mode == "copilot_alert_only":
        raise SystemExit("config/account_profile.json execution_mode is copilot_alert_only: the engine never sends "
                         "orders to this account. Use the dashboard co-pilot (Live Engine tab) and execute in MT5.")
    load_env()
    risk, session = load_risk(), load_session()
    news: NewsCalendar = load_news(args.news)
    journal = Journal(args.journal or os.environ.get("MSLE_JOURNAL") or "data/msle.sqlite")
    if args.broker == "mock":
        from .mock_mt5 import MockMT5                             # noqa: PLC0415
        broker = MockMT5(balance=risk.initial_balance, symbol=risk.symbol)
        market = random_walk(broker)
    else:
        broker, market = connect_mt5(risk.symbol), None
    tg = None
    if not args.no_telegram:
        from .telegram import Telegram                            # noqa: PLC0415
        token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
        if token and chat:
            tg = Telegram(token, chat)
        else:
            print("Telegram off: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set", file=sys.stderr)
    ex = Executor(broker, journal, risk.symbol, risk.magic)
    gk = RiskGatekeeper(broker, ex, journal, risk, session, news)
    engine = Engine(broker, gk, journal, NullStrategy(), args.tf, tg)

    async def go():
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        import signal                                             # noqa: PLC0415
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:                           # Windows: Ctrl-C raises KeyboardInterrupt
                pass
        await engine.run(stop, args.poll, market=market)

    try:
        asyncio.run(go())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
