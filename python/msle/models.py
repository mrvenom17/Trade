"""Value types shared by strategy, gatekeeper and executor. No broker imports here."""
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class State(StrEnum):
    INIT = "INIT"
    ARMED = "ARMED"                # in session, flat, accepting intents
    IN_POSITION = "IN_POSITION"
    FLATTENING = "FLATTENING"      # closing everything; retried every supervise() until flat
    LOCKED_DD = "LOCKED_DD"        # daily loss cap or tilt lock; clears at next trading-day reset
    SLEEP = "SLEEP"                # outside session windows
    KILLED = "KILLED"              # overall floor breach or /kill; manual reset only


@dataclass(frozen=True)
class Tick:
    ts: datetime
    bid: float
    ask: float


@dataclass(frozen=True)
class OrderIntent:
    """What a strategy may emit. Distances are in price units (USD per oz for XAUUSD)."""
    id: str
    ts: datetime
    side: int                      # +1 buy, -1 sell
    sl_distance: float
    tp_distance: float
    atr: float
    signal_price: float
    prob: float | None = None      # meta-labeler P(TP before SL); enables Kelly scaling
    strategy: str = ""


@dataclass(frozen=True)
class Decision:
    intent_id: str
    approved: bool
    gate: str                      # which gate rejected, or "ok"
    reason: str
    volume: float = 0.0


@dataclass(frozen=True)
class Fill:
    intent_id: str
    ticket: int
    side: int
    volume: float
    signal_price: float
    fill_price: float
    sl: float
    tp: float

    @property
    def slippage(self) -> float:
        """Adverse slippage in price units (positive = worse than signal)."""
        return (self.fill_price - self.signal_price) * self.side
