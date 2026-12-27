"""MT5 executor: turns an approved intent into a server-side bracket order, and flattens.
Only the gatekeeper calls it. Idempotent per intent id (carried in the order comment)."""
from datetime import datetime

from . import broker as m
from .journal import Journal
from .models import Fill, OrderIntent


class Executor:
    def __init__(self, broker: m.Broker, journal: Journal, symbol: str, magic: int,
                 deviation_points: int = 30, retries: int = 3, filling: int = m.ORDER_FILLING_IOC,
                 alert_only: bool = False):
        self.alert_only = alert_only           # copilot_alert_only: this executor never sends anything
        self.b, self.j = broker, journal
        self.symbol, self.magic = symbol, magic
        self.deviation, self.retries, self.filling = deviation_points, retries, filling

    def _positions(self):
        return self.b.positions_get(symbol=self.symbol) or ()

    def _find(self, intent_id: str):
        return next((p for p in self._positions() if p.comment == intent_id[:31]), None)

    def _fill(self, it: OrderIntent, p, now: datetime) -> Fill:
        f = Fill(it.id, p.ticket, it.side, p.volume, it.signal_price, p.price_open, p.sl, p.tp)
        self.j.log(now, "fill", ticket=f.ticket, intent=it.id, side=f.side, volume=f.volume,
                   signal_price=f.signal_price, fill_price=f.fill_price, slippage=f.slippage, sl=f.sl, tp=f.tp)
        return f

    def _refuse(self, now, what):
        self.j.log(now, "exec_refused", reason=f"execution_mode copilot_alert_only: {what} not sent")
        raise PermissionError("execution_mode is copilot_alert_only: automated orders are disabled")

    def send(self, it: OrderIntent, volume: float, now: datetime) -> Fill | None:
        if self.alert_only:
            self._refuse(now, f"order for intent {it.id}")
        if self._find(it.id):
            self.j.log(now, "exec_error", intent=it.id, reason="duplicate intent id: position already exists")
            return None
        digits = self.b.symbol_info(self.symbol).digits
        for attempt in range(1, self.retries + 1):
            tick = self.b.symbol_info_tick(self.symbol)
            price = tick.ask if it.side > 0 else tick.bid
            req = {
                "action": m.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": volume,
                "type": m.ORDER_TYPE_BUY if it.side > 0 else m.ORDER_TYPE_SELL, "price": price,
                "sl": round(price - it.side * it.sl_distance, digits),
                "tp": round(price + it.side * it.tp_distance, digits),
                "deviation": self.deviation, "magic": self.magic, "comment": it.id[:31],
                "type_time": m.ORDER_TIME_GTC, "type_filling": self.filling,
            }
            chk = self.b.order_check(req)
            if chk is None or chk.retcode != 0:
                self.j.log(now, "exec_error", intent=it.id, reason=f"order_check retcode {getattr(chk, 'retcode', None)}")
                return None
            res = self.b.order_send(req)
            if res is None or res.retcode in m.RETRYABLE:
                # No reply can still mean it executed: look before resending, never double up.
                if p := self._find(it.id):
                    return self._fill(it, p, now)
                self.j.log(now, "exec_retry", intent=it.id, attempt=attempt, retcode=getattr(res, "retcode", None))
                continue
            if res.retcode == m.TRADE_RETCODE_DONE:
                p = next((p for p in self._positions() if p.ticket == res.order), None) or self._find(it.id)
                if p:
                    return self._fill(it, p, now)
            self.j.log(now, "exec_error", intent=it.id, reason=f"order_send retcode {res.retcode}")
            return None
        self.j.log(now, "exec_error", intent=it.id, reason=f"gave up after {self.retries} attempts")
        return None

    def flatten_all(self, now: datetime) -> int:
        """One pass: close every position on the symbol at market and delete pending orders.
        Returns how many positions remain; the gatekeeper calls again until it is 0."""
        if self.alert_only:
            self._refuse(now, "flatten")
        for o in self.b.orders_get(symbol=self.symbol) or ():
            self.b.order_send({"action": m.TRADE_ACTION_REMOVE, "order": o.ticket})
        for p in self._positions():
            tick = self.b.symbol_info_tick(self.symbol)
            buy = p.type == m.POSITION_TYPE_BUY
            res = self.b.order_send({
                "action": m.TRADE_ACTION_DEAL, "symbol": self.symbol, "position": p.ticket, "volume": p.volume,
                "type": m.ORDER_TYPE_SELL if buy else m.ORDER_TYPE_BUY, "price": tick.bid if buy else tick.ask,
                "deviation": self.deviation, "magic": self.magic, "comment": "flatten",
                "type_time": m.ORDER_TIME_GTC, "type_filling": self.filling,
            })
            self.j.log(now, "flatten", ticket=p.ticket, retcode=getattr(res, "retcode", None))
        return len(self._positions())
