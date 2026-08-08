"""Shared tick data structure used by every data provider."""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class Tick:
    """One market data update for a single instrument.

    This mirrors the fields a real broker feed (e.g. Zerodha Kite's
    'full' mode quote) gives you, so simulated and live providers are
    interchangeable from the rest of the pipeline's point of view.
    """
    symbol: str
    timestamp: datetime
    ltp: float          # Last Traded Price
    ltq: int             # Last Traded Quantity (this tick's trade size)
    volume: int           # Cumulative volume traded today
    bid_price: float
    bid_qty: int
    ask_price: float
    ask_qty: int
