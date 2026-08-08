"""
Requirement: Trading Logic + labeled data for the ML model.

For every SMMA crossover, we open a paper trade at that LTP. The trade
stays open until the *opposite* crossover fires (per the spec's exit
rule), at which point we close it and compute P/L. Each closed trade
becomes one labeled training example: the feature snapshot captured at
entry, paired with whether it ended up profitable.

This is also what powers the live "accept / avoid" recommendation: at
the moment a new crossover fires, we snapshot the same features and ask
the trained model for a probability, before we know the outcome.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class OpenTrade:
    symbol: str
    direction: str          # "BUY" or "SELL"
    entry_time: datetime
    entry_price: float
    features: Dict[str, float]


@dataclass
class ClosedTrade:
    symbol: str
    direction: str
    entry_time: datetime
    entry_price: float
    exit_time: datetime
    exit_price: float
    pnl: float
    profitable: bool
    features: Dict[str, float]


class TradeTracker:
    """One instance covers the whole universe; keyed internally by symbol."""

    def __init__(self):
        self._open: Dict[str, OpenTrade] = {}
        self.closed_trades: List[ClosedTrade] = []

    def open_trade(self, symbol: str, direction: str, price: float,
                    timestamp: datetime, features: Dict[str, float]):
        # A new signal exits whatever was open (per spec: exit trade when
        # the opposite crossover fires) before opening the new one.
        self.maybe_close_on_opposite_signal(symbol, direction, price, timestamp)
        self._open[symbol] = OpenTrade(symbol, direction, timestamp, price, features)

    def maybe_close_on_opposite_signal(self, symbol: str, new_direction: str,
                                        price: float, timestamp: datetime) -> Optional[ClosedTrade]:
        open_trade = self._open.get(symbol)
        if not open_trade or open_trade.direction == new_direction:
            return None

        pnl = price - open_trade.entry_price
        # For a BUY trade, positive price move = profit.
        # For a SELL trade, spec defines P/L the same way (Sell LTP - Buy LTP
        # framing per the assignment's own formula), so we keep it symmetric
        # but flip the profitable sign for SELL since a falling price is the win.
        profitable = pnl > 0 if open_trade.direction == "BUY" else pnl < 0

        closed = ClosedTrade(
            symbol=symbol,
            direction=open_trade.direction,
            entry_time=open_trade.entry_time,
            entry_price=open_trade.entry_price,
            exit_time=timestamp,
            exit_price=price,
            pnl=pnl if open_trade.direction == "BUY" else -pnl,
            profitable=profitable,
            features=open_trade.features,
        )
        self.closed_trades.append(closed)
        del self._open[symbol]
        return closed

    def open_for(self, symbol: str) -> Optional[OpenTrade]:
        return self._open.get(symbol)
