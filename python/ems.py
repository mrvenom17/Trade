"""
Execution router for Zerodha Kite (single instrument, LIMIT orders only).

  submit()  → parent in WAL → children sliced under the freeze quantity
  poll_loop → fills (WAL + Engine.on_fill), terminal states, timeouts
  timeout   → Engine.reevaluate(): HOLD → cancel | MAKER/TAKER → re-price (modify)
              mod_count ≥ 7 → cancel and re-place fresh (Kite rejects after 10)
  errors    → 429 / 5xx / transport: exponential backoff (place_order adopts a landed
              order by its unique tag instead of double-placing); margin → halt entries;
              freeze-quantity InputException → halve the slice; TokenException → halt + alert
  restart   → recover_fills() + reconcile(): positions polled at 0/2/6/14 s,
              mismatch → LEASE_LOCK in WAL + webhook (hard halt)

"Taker" orders are marketable limits (touch ± 1 tick), never MARKET: no market-protection
surprises and the slippage matches the friction model.
"""
import asyncio
import logging
import time
import uuid
from dataclasses import dataclass

import requests
from kiteconnect.exceptions import (DataException, GeneralException, InputException, NetworkException,
                                    OrderException, TokenException)

from engine import HOLD, MODE_NAMES, TAKER

log = logging.getLogger("msle.ems")

MOD_RECYCLE = 7                     # Kite rejects modifications past 10; recycle well before
TERMINAL = {"COMPLETE", "CANCELLED", "REJECTED"}
TAG_PREFIX = "msle"
RETRYABLE = (NetworkException, GeneralException, DataException, requests.RequestException)


def _is_margin(msg):
    msg = (msg or "").lower()
    return any(k in msg for k in ("margin", "insufficient", "funds"))


@dataclass
class Child:
    order_id: str
    side: str
    qty: int
    price: float
    mode: int
    placed_at: float
    mod_count: int = 0
    filled: int = 0
    avg: float = 0.0
    cancelling: bool = False
    replace_mode: int = -1          # ≥ 0: re-place the remainder in this mode once CANCELLED


class EMS:
    RECONCILE_BACKOFF = (2, 4, 8)   # 14 s total

    def __init__(self, kite, wal, engine, cfg):
        self.kite, self.wal, self.engine, self.cfg = kite, wal, engine, cfg
        self.children: dict[str, Child] = {}
        self.parent_id = None
        self.slice = max(engine.lot, (cfg.freeze_qty - 1) // engine.lot * engine.lot)

    @property
    def busy(self):
        return self.parent_id is not None

    # ── broker calls ───────────────────────────────────────────────────────
    async def _call(self, fn, *a, adopt_tag=None, **kw):
        """Blocking Kite call off-loop with backoff on 429 / 5xx / transport errors."""
        for attempt in range(5):
            try:
                return await asyncio.to_thread(fn, *a, **kw)
            except RETRYABLE as e:
                code = getattr(e, "code", 0)
                if attempt == 4 or not (code == 429 or code >= 500 or isinstance(e, requests.RequestException)):
                    raise
                if adopt_tag:            # a timed-out place_order may still have landed
                    hit = [o for o in await asyncio.to_thread(self.kite.orders) if o.get("tag") == adopt_tag]
                    if hit:
                        return hit[0]["order_id"]
                delay = 0.5 * 2 ** attempt
                log.warning("%s: %s — retry in %.1fs", getattr(fn, "__name__", fn), e, delay)
                await asyncio.sleep(delay)

    def _price(self, side, mode):
        e = self.engine
        bid, ask = (e.bid, e.ask) if e.bid > 0 and e.ask > 0 else (e.ltp, e.ltp)
        if mode == TAKER:
            p = ask + e.tick if side == "BUY" else bid - e.tick
        else:                                           # passive, at the near touch
            p = bid if side == "BUY" else ask
        return round(round(p / e.tick) * e.tick, 2)

    async def webhook(self, text):
        log.critical(text)
        if self.cfg.webhook_url:
            try:
                await asyncio.to_thread(requests.post, self.cfg.webhook_url, json={"text": f"[MSLE] {text}"}, timeout=5)
            except Exception:
                log.exception("webhook failed")

    async def _margin_halt(self, msg):
        self.engine.halt_entries = True
        await self.wal.set_kill("MARGIN", msg)
        await self.webhook(f"margin rejection, new entries halted: {msg}")

    # ── order lifecycle ────────────────────────────────────────────────────
    async def submit(self, units, mode, alpha):
        side, qty = ("BUY" if units > 0 else "SELL"), abs(units)
        self.parent_id = uuid.uuid4().hex[:12]
        await self.wal.parent(self.parent_id, self.engine.symbol, side, qty, MODE_NAMES[mode], alpha)
        await self._place_slices(side, qty, mode)
        if not self.children:
            await self._finish("ABORTED")

    async def _place_slices(self, side, qty, mode):
        while qty > 0:
            q = min(qty, self.slice)
            try:
                await self._place(side, q, mode)
                qty -= q
            except (InputException, OrderException) as e:
                if "freeze" in str(e).lower() and self.slice > self.engine.lot:
                    self.slice = max(self.engine.lot, self.slice // 2 // self.engine.lot * self.engine.lot)
                    log.warning("freeze-qty reject, slice → %d", self.slice)
                elif _is_margin(str(e)):
                    return await self._margin_halt(str(e))
                else:
                    log.error("order rejected: %s", e)
                    return
            except TokenException as e:
                self.engine.halt_entries = True
                return await self.webhook(f"Kite token invalid, re-login needed: {e}")
            except Exception:
                log.exception("place failed")
                return

    async def _place(self, side, qty, mode):
        tag = TAG_PREFIX + uuid.uuid4().hex[:12]
        price = self._price(side, mode)
        oid = await self._call(
            self.kite.place_order, adopt_tag=tag, variety="regular", exchange="NFO",
            tradingsymbol=self.engine.symbol, transaction_type=side, quantity=qty, product=self.cfg.product,
            order_type="LIMIT", price=price, validity="DAY", tag=tag, algo_id=self.cfg.algo_id or None)
        self.children[oid] = Child(oid, side, qty, price, mode, time.monotonic())
        await self.wal.child(oid, self.parent_id, qty, price, 0, "OPEN")
        log.info("placed %s %s %d @ %.2f (%s)", oid, side, qty, price, MODE_NAMES[mode])

    async def _cancel(self, ch, replace_mode=-1):
        ch.cancelling, ch.replace_mode = True, replace_mode
        try:
            await self._call(self.kite.cancel_order, variety="regular", order_id=ch.order_id)
        except Exception as e:           # usually: already complete
            log.warning("cancel %s: %s", ch.order_id, e)

    async def cancel_all(self):
        for ch in list(self.children.values()):
            await self._cancel(ch)

    async def _finish(self, status):
        await self.wal.parent_status(self.parent_id, status)
        self.parent_id = None
        if self.engine.killed:           # kill switch: flatten as soon as working orders are gone
            asyncio.get_running_loop().create_task(self.engine.decide())

    async def poll_loop(self):
        while True:
            await asyncio.sleep(1.0)
            try:
                await self.poll_once()
            except Exception:
                log.exception("order poll failed")

    async def poll_once(self):
        if not self.children:
            return
        orders = {o["order_id"]: o for o in await self._call(self.kite.orders)}
        for oid, ch in list(self.children.items()):
            if oid in orders:
                await self._sync(ch, orders[oid])
        if self.busy and not self.children:
            await self._finish("DONE")

    async def _sync(self, ch, o):
        filled = int(o.get("filled_quantity") or 0)
        if filled > ch.filled:
            avg = float(o["average_price"])
            inc = filled - ch.filled
            px = (avg * filled - ch.avg * ch.filled) / inc
            ch.filled, ch.avg = filled, avg
            await self.wal.fill(ch.order_id, self.engine.symbol, ch.side, inc, px)
            self.engine.on_fill(ch.side, inc, px)
        status = o["status"]
        if status in TERMINAL:
            del self.children[ch.order_id]
            await self.wal.child(ch.order_id, self.parent_id, ch.qty, ch.price, ch.mod_count, status)
            if status == "REJECTED":
                log.error("order %s rejected: %s", ch.order_id, o.get("status_message"))
                if _is_margin(o.get("status_message")):
                    await self._margin_halt(o["status_message"])
            elif status == "CANCELLED" and ch.replace_mode >= 0 and ch.filled < ch.qty:
                await self._place_slices(ch.side, ch.qty - ch.filled, ch.replace_mode)
        elif not ch.cancelling and time.monotonic() - ch.placed_at > self.cfg.passive_timeout_s:
            await self._on_timeout(ch)

    async def _on_timeout(self, ch):
        mode = self.engine.reevaluate(ch.side, ch.qty - ch.filled)
        if mode == HOLD:
            return await self._cancel(ch)
        if ch.mod_count >= MOD_RECYCLE:
            return await self._cancel(ch, replace_mode=mode)
        price = self._price(ch.side, mode)
        if price != ch.price:
            try:
                await self._call(self.kite.modify_order, variety="regular", order_id=ch.order_id, price=price)
            except Exception as e:
                log.warning("modify %s: %s", ch.order_id, e)
                return
            ch.mod_count += 1
            ch.price, ch.mode = price, mode
            await self.wal.child(ch.order_id, self.parent_id, ch.qty, price, ch.mod_count, "OPEN")
        ch.placed_at = time.monotonic()

    # ── crash recovery ─────────────────────────────────────────────────────
    async def cancel_open_orders(self):
        """Startup: cancel our working orders and book any fills the WAL missed while down."""
        for o in await self._call(self.kite.orders):
            if o["tradingsymbol"] != self.engine.symbol or not (o.get("tag") or "").startswith(TAG_PREFIX):
                continue
            if o["status"] not in TERMINAL:
                await self._call(self.kite.cancel_order, variety="regular", order_id=o["order_id"])
            missing = int(o.get("filled_quantity") or 0) - await self.wal.filled_qty(o["order_id"])
            if missing > 0:
                log.warning("recovering %d unrecorded fill units on %s", missing, o["order_id"])
                await self.wal.fill(o["order_id"], self.engine.symbol, o["transaction_type"], missing,
                                    float(o["average_price"]))

    async def reconcile(self, expected):
        got = None
        for delay in (*self.RECONCILE_BACKOFF, None):
            try:
                net = (await self._call(self.kite.positions))["net"]
                got = sum(p["quantity"] for p in net
                          if p["tradingsymbol"] == self.engine.symbol and p["exchange"] == "NFO")
            except Exception as e:
                log.warning("positions poll failed: %s", e)
            if got == expected:
                return True
            if delay is None:
                break
            log.warning("reconcile WAL=%s broker=%s — retry in %ds", expected, got, delay)
            await asyncio.sleep(delay)
        reason = f"position mismatch WAL={expected} broker={got} on {self.engine.symbol}"
        await self.wal.set_kill("LEASE_LOCK", reason)
        await self.webhook(f"HARD HALT: {reason}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Self-check against a fake Kite (no network)
# ─────────────────────────────────────────────────────────────────────────────
def _selftest():
    import tempfile
    from types import SimpleNamespace

    from engine import MAKER, Config
    from wal import WAL

    class FakeKite:
        def __init__(self):
            self.book, self.n, self.freeze, self.net, self.fail_next = {}, 0, None, 0, []

        def place_order(self, **k):
            if self.freeze and k["quantity"] > self.freeze:
                raise InputException("Quantity exceeds freeze limit")
            self.n += 1
            oid = str(self.n)
            self.book[oid] = dict(order_id=oid, tag=k["tag"], tradingsymbol=k["tradingsymbol"], status="OPEN",
                                  transaction_type=k["transaction_type"], quantity=k["quantity"],
                                  filled_quantity=0, average_price=0.0, price=k["price"], mods=0)
            if self.fail_next:           # order landed but the HTTP response was lost
                self.fail_next.pop()
                raise requests.Timeout("read timeout")
            return oid

        def modify_order(self, variety, order_id, price, **_):
            o = self.book[order_id]
            o["mods"] += 1
            assert o["mods"] <= 10, "Kite would reject this modification"
            o["price"] = price

        def cancel_order(self, variety, order_id, **_):
            self.book[order_id]["status"] = "CANCELLED"

        def orders(self):
            return [dict(o) for o in self.book.values()]

        def positions(self):
            return {"net": [{"tradingsymbol": "NIFTYFUT", "exchange": "NFO", "quantity": self.net}]}

        def fill(self, oid, total, avg):
            o = self.book[oid]
            o["filled_quantity"], o["average_price"] = total, avg
            if total == o["quantity"]:
                o["status"] = "COMPLETE"

    class FakeEngine(SimpleNamespace):
        def on_fill(self, side, qty, px):
            self.pos += qty if side == "BUY" else -qty
            self.fills.append((side, qty, round(px, 4)))

        def reevaluate(self, side, qty):
            return MAKER

        async def decide(self):
            pass

    async def run():
        kite = FakeKite()
        eng = FakeEngine(symbol="NIFTYFUT", lot=65, tick=0.05, bid=100.0, ask=100.1, ltp=100.0,
                         killed=False, halt_entries=False, pos=0, fills=[])
        wal = WAL(tempfile.mktemp(suffix=".duckdb"))
        ems = EMS(kite, wal, eng, Config(passive_timeout_s=0.0))
        ems.RECONCILE_BACKOFF = (0, 0, 0)
        assert ems.slice == 1755

        # freeze rejects → slice halves until it fits; every child ≤ freeze, total preserved
        kite.freeze = 650
        await ems.submit(1300, MAKER, 1e-4)
        qtys = sorted(c.qty for c in ems.children.values())
        assert sum(qtys) == 1300 and max(qtys) <= 650, qtys

        # partial fills → incremental price, WAL + engine updated
        oid = next(iter(ems.children))
        kite.fill(oid, 200, 100.0)
        await ems.poll_once()
        kite.fill(oid, 390, 100.5)
        await ems.poll_once()
        assert eng.fills[:2] == [("BUY", 200, 100.0), ("BUY", 190, round((100.5 * 390 - 20000) / 190, 4))]
        assert await wal.net_qty("NIFTYFUT") == 390 == eng.pos

        # moving book + timeout → modify each poll; at 7 mods cancel + re-place, Kite never sees > 10
        for i in range(10):
            eng.bid += 0.05
            await ems.poll_once()
        first = [o for o in kite.book.values() if o["status"] == "CANCELLED" and o["mods"] == MOD_RECYCLE]
        assert first, "expected a recycled order"
        assert sum(c.qty for c in ems.children.values()) == 910   # 1300 - 390 filled, still working

        # kill: cancel everything, parent closes
        await ems.cancel_all()
        await ems.poll_once()
        assert not ems.busy and not ems.children

        # place_order timeout after the order landed → adopted, not duplicated
        kite.fail_next = [1]
        n_before = kite.n
        await ems.submit(65, TAKER, 1e-3)
        assert kite.n == n_before + 1 and len(ems.children) == 1

        # reconcile: mismatch → LEASE_LOCK persisted; match → ok
        kite.net = 5
        assert not await ems.reconcile(390)
        assert "LEASE_LOCK" in await wal.active_kills()
        kite.net = 390
        assert await ems.reconcile(390)
        print("ems selftest OK")

    asyncio.run(run())


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    _selftest()
