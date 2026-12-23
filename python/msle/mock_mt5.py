"""In-memory MetaTrader5 stand-in: market fills, server-side SL/TP, floating PnL, deal history,
and failure injection (retcodes, lost replies, slippage). Prices are XAUUSD-like by default:
point 0.01, contract 100 oz, so 1.00 move = 100 USD per lot."""
from collections import deque
from datetime import datetime
from types import SimpleNamespace as NS

from . import broker as m


class MockMT5:
    def __init__(self, balance=100_000.0, symbol="XAUUSD", point=0.01, digits=2, contract=100.0,
                 commission_per_lot=7.0, stops_level=0, volume_min=0.01, volume_step=0.01, volume_max=100.0):
        self.balance = balance
        self.symbol = symbol
        self.contract = contract
        self.commission_per_lot = commission_per_lot
        self.info = NS(name=symbol, point=point, digits=digits, trade_tick_size=point,
                       trade_tick_value=point * contract, trade_stops_level=stops_level,
                       volume_min=volume_min, volume_step=volume_step, volume_max=volume_max)
        self.tick = None
        self.positions: dict[int, NS] = {}
        self.orders: dict[int, NS] = {}
        self.deals: list[NS] = []
        self.sent: list[dict] = []           # every order_send request, for assertions
        self.fail_retcodes: deque[int] = deque()
        self.lose_replies = 0                # next N sends execute but return None
        self.slippage = 0.0                  # adverse price added to market entries
        self._id = 1000

    # ---- test controls -------------------------------------------------------------------
    def set_tick(self, bid: float, ask: float, ts: datetime):
        self.tick = NS(time_msc=int(ts.timestamp() * 1000), bid=bid, ask=ask)
        for p in list(self.positions.values()):
            px = bid if p.type == m.POSITION_TYPE_BUY else ask
            d = 1 if p.type == m.POSITION_TYPE_BUY else -1
            if p.sl and (px - p.sl) * d <= 0:
                self._close(p, px)           # gaps fill at market, not at the stop
            elif p.tp and (px - p.tp) * d >= 0:
                self._close(p, p.tp)
            else:
                p.profit = self._pnl(p, px)

    def add_order(self):
        """A resting pending order, for flatten tests."""
        self._id += 1
        self.orders[self._id] = NS(ticket=self._id, symbol=self.symbol)
        return self._id

    # ---- MetaTrader5 surface -------------------------------------------------------------
    def account_info(self):
        eq = self.balance + sum(p.profit for p in self.positions.values())
        return NS(balance=self.balance, equity=eq, margin_free=eq)

    def symbol_info(self, symbol):
        return self.info if symbol == self.symbol else None

    def symbol_info_tick(self, symbol):
        return self.tick if symbol == self.symbol else None

    def positions_get(self, *, symbol):
        return tuple(p for p in self.positions.values() if p.symbol == symbol)

    def orders_get(self, *, symbol):
        return tuple(o for o in self.orders.values() if o.symbol == symbol)

    def history_deals_get(self, *, position):
        return tuple(d for d in self.deals if d.position_id == position)

    def order_check(self, req):
        if self.tick is None:
            return NS(retcode=m.TRADE_RETCODE_MARKET_CLOSED)
        if req["action"] == m.TRADE_ACTION_DEAL and not (
                self.info.volume_min <= req["volume"] <= self.info.volume_max):
            return NS(retcode=m.TRADE_RETCODE_INVALID_VOLUME)
        return NS(retcode=0)

    def order_send(self, req):
        self.sent.append(dict(req))
        if self.fail_retcodes:
            return NS(retcode=self.fail_retcodes.popleft(), order=0, deal=0, volume=0.0, price=0.0, comment="")
        if req["action"] == m.TRADE_ACTION_REMOVE:
            self.orders.pop(req["order"], None)
            res = NS(retcode=m.TRADE_RETCODE_DONE, order=req["order"], deal=0, volume=0.0, price=0.0, comment="")
        elif "position" in req:
            p = self.positions[req["position"]]
            px = self.tick.bid if p.type == m.POSITION_TYPE_BUY else self.tick.ask
            deal = self._close(p, px)
            res = NS(retcode=m.TRADE_RETCODE_DONE, order=deal.ticket, deal=deal.ticket, volume=p.volume,
                     price=px, comment=req.get("comment", ""))
        else:
            buy = req["type"] == m.ORDER_TYPE_BUY
            px = (self.tick.ask + self.slippage) if buy else (self.tick.bid - self.slippage)
            self._id += 1
            p = NS(ticket=self._id, symbol=req["symbol"], type=m.POSITION_TYPE_BUY if buy else m.POSITION_TYPE_SELL,
                   volume=req["volume"], price_open=px, sl=req.get("sl", 0.0), tp=req.get("tp", 0.0),
                   profit=0.0, magic=req.get("magic", 0), comment=req.get("comment", ""))
            self.positions[p.ticket] = p
            self.deals.append(NS(ticket=self._id, position_id=p.ticket, entry=m.DEAL_ENTRY_IN, price=px,
                                 volume=p.volume, profit=0.0, commission=0.0, swap=0.0, fee=0.0))
            res = NS(retcode=m.TRADE_RETCODE_DONE, order=p.ticket, deal=p.ticket, volume=p.volume,
                     price=px, comment=p.comment)
        if self.lose_replies:
            self.lose_replies -= 1
            return None
        return res

    # ---- internals -----------------------------------------------------------------------
    def _pnl(self, p, px):
        d = 1 if p.type == m.POSITION_TYPE_BUY else -1
        return (px - p.price_open) * d * p.volume * self.contract

    def _close(self, p, px):
        self._id += 1
        deal = NS(ticket=self._id, position_id=p.ticket, entry=m.DEAL_ENTRY_OUT, price=px, volume=p.volume,
                  profit=self._pnl(p, px), commission=-self.commission_per_lot * p.volume, swap=0.0, fee=0.0)
        self.deals.append(deal)
        self.balance += deal.profit + deal.commission
        del self.positions[p.ticket]
        return deal
