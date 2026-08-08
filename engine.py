"""
The engine is the glue: for every incoming tick it
  1. updates the rolling aggregator (ETQ / avg price / LTQ windows)
  2. updates SMMA(20) and SMMA(120)
  3. checks for a crossover; if one fires, builds the feature snapshot,
     asks the ML model for an accept/avoid call, opens/closes paper
     trades, and records a labeled example when a trade closes
  4. runs the price + liquidity screen
  5. republishes one consolidated row of state per symbol for the dashboard

All of it is pure Python state manipulation -- no UI code here, so it's
independently testable and reusable if you swap the Tkinter dashboard
for a web one later.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from . import config, screener
from .aggregator import RollingWindowAggregator
from .indicators import SMMA, CrossoverDetector
from .ml.features import build_features
from .ml.model import CrossoverModel
from .tick import Tick
from .trade_tracker import TradeTracker


@dataclass
class SymbolRow:
    """One row of the live dashboard table."""
    symbol: str
    ltp: float = 0.0
    smma_fast: Optional[float] = None
    smma_slow: Optional[float] = None
    etq_5: int = 0
    etq_20: int = 0
    etq_60: int = 0
    avg_price_20: float = 0.0
    avg_price_60: float = 0.0
    bid_price: float = 0.0
    bid_qty: int = 0
    ask_price: float = 0.0
    ask_qty: int = 0
    passes_screen: bool = False
    last_signal: Optional[str] = None
    last_signal_time: Optional[datetime] = None
    last_decision: Optional[str] = None
    last_confidence: Optional[float] = None
    last_explanation: str = ""


@dataclass
class SignalEvent:
    symbol: str
    direction: str
    timestamp: datetime
    ltp: float
    decision: str
    confidence: float
    explanation: str


class _SymbolEngine:
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.aggregator = RollingWindowAggregator()
        self.smma_fast = SMMA(config.SMMA_FAST_PERIOD)
        self.smma_slow = SMMA(config.SMMA_SLOW_PERIOD)
        self.crossover = CrossoverDetector()


class ScreenerEngine:
    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self._engines: Dict[str, _SymbolEngine] = {s: _SymbolEngine(s) for s in symbols}
        self.rows: Dict[str, SymbolRow] = {s: SymbolRow(symbol=s) for s in symbols}
        self.trade_tracker = TradeTracker()
        self.model = CrossoverModel()
        self.signal_log: List[SignalEvent] = []
        self._ticks_since_retrain = 0

    def on_tick(self, tick: Tick) -> Optional[SignalEvent]:
        se = self._engines.get(tick.symbol)
        if se is None:
            return None

        se.aggregator.add_tick(tick)
        fast = se.smma_fast.update(tick.ltp)
        slow = se.smma_slow.update(tick.ltp)

        row = self.rows[tick.symbol]
        row.ltp = tick.ltp
        row.smma_fast = fast
        row.smma_slow = slow
        row.bid_price, row.bid_qty = tick.bid_price, tick.bid_qty
        row.ask_price, row.ask_qty = tick.ask_price, tick.ask_qty
        row.passes_screen = screener.passes_screen(tick)

        now = tick.timestamp
        row.etq_5 = se.aggregator.etq(now, 5)
        row.etq_20 = se.aggregator.etq(now, 20)
        row.etq_60 = se.aggregator.etq(now, 60)
        row.avg_price_20 = se.aggregator.avg_price(now, 20)
        row.avg_price_60 = se.aggregator.avg_price(now, 60)

        event = None
        signal = se.crossover.check(fast, slow) if (fast and slow) else None
        if signal:
            features = build_features(
                direction=signal,
                ltp=tick.ltp,
                smma_fast=fast,
                smma_slow=slow,
                etq_5=row.etq_5,
                etq_20=row.etq_20,
                avg_price_20=row.avg_price_20,
                ltq_burst_ratio=se.aggregator.ltq_burst_ratio(now),
            )
            decision, confidence, explanation = self.model.predict(features)

            # Close any opposite open trade (records a labeled example),
            # then open the new one.
            self.trade_tracker.open_trade(tick.symbol, signal, tick.ltp, now, features)

            row.last_signal = signal
            row.last_signal_time = now
            row.last_decision = decision
            row.last_confidence = confidence
            row.last_explanation = explanation

            event = SignalEvent(tick.symbol, signal, now, tick.ltp, decision, confidence, explanation)
            self.signal_log.append(event)
            self.signal_log = self.signal_log[-200:]  # cap memory

        self._ticks_since_retrain += 1
        return event

    # ---------------------------------------------------------------- training
    def labeled_dataset(self):
        from .ml.features import to_vector
        X = [to_vector(t.features) for t in self.trade_tracker.closed_trades]
        y = [1 if t.profitable else 0 for t in self.trade_tracker.closed_trades]
        return X, y

    def retrain_if_ready(self, min_new_trades: int = 30):
        X, y = self.labeled_dataset()
        if len(y) < 20:
            return None
        try:
            metrics = self.model.train(X, y)
            self.model.save()
            self._ticks_since_retrain = 0
            return metrics
        except ValueError:
            return None

    # ---------------------------------------------------------------- reporting
    def screened_rows(self) -> List[SymbolRow]:
        return [r for r in self.rows.values() if r.passes_screen]

    def all_rows(self) -> List[SymbolRow]:
        return list(self.rows.values())
