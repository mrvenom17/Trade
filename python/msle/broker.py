"""The broker surface MSLE uses: a subset of the MetaTrader5 Python module, by name and shape.

The live adapter in Phase 3 is the `MetaTrader5` module itself (after mt5.initialize/login);
`MockMT5` implements the same calls for tests and --sim. Only the gatekeeper and executor
may import this module; strategies may not (enforced in tests/test_strategy_isolation.py).
Constant values are MetaTrader5's own.
"""
from typing import Any, Protocol

TRADE_ACTION_DEAL = 1
TRADE_ACTION_REMOVE = 8
ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1
POSITION_TYPE_BUY = 0
POSITION_TYPE_SELL = 1
ORDER_TIME_GTC = 0
ORDER_FILLING_FOK = 0
ORDER_FILLING_IOC = 1
ORDER_FILLING_RETURN = 2
DEAL_ENTRY_IN = 0
DEAL_ENTRY_OUT = 1

TRADE_RETCODE_REQUOTE = 10004
TRADE_RETCODE_REJECT = 10006
TRADE_RETCODE_DONE = 10009
TRADE_RETCODE_INVALID_VOLUME = 10014
TRADE_RETCODE_MARKET_CLOSED = 10018
TRADE_RETCODE_NO_MONEY = 10019
TRADE_RETCODE_PRICE_CHANGED = 10020
TRADE_RETCODE_PRICE_OFF = 10021
RETRYABLE = {TRADE_RETCODE_REQUOTE, TRADE_RETCODE_PRICE_CHANGED, TRADE_RETCODE_PRICE_OFF}


class Broker(Protocol):
    """Fields used on returned records (MetaTrader5 names):
    account_info: balance, equity, margin_free
    symbol_info: point, digits, trade_tick_size, trade_tick_value, trade_stops_level,
                 volume_min, volume_step, volume_max
    symbol_info_tick: time_msc, bid, ask
    positions_get: ticket, type, volume, price_open, sl, tp, profit, magic, comment, symbol
    orders_get: ticket, symbol
    history_deals_get: position_id, entry, profit, commission, swap, fee
    order_check / order_send result: retcode, order, deal, volume, price, comment (None = no reply)
    """

    def account_info(self) -> Any: ...
    def symbol_info(self, symbol: str) -> Any: ...
    def symbol_info_tick(self, symbol: str) -> Any: ...
    def positions_get(self, *, symbol: str) -> tuple: ...
    def orders_get(self, *, symbol: str) -> tuple: ...
    def history_deals_get(self, *, position: int) -> tuple: ...
    def order_check(self, request: dict) -> Any: ...
    def order_send(self, request: dict) -> Any: ...
