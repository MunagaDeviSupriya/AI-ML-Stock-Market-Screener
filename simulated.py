"""
Simulated live market data provider.

Why this exists
----------------
Real NSE tick-by-tick market depth (bid/ask quantities, LTQ per trade) is
only available through a paid, authenticated broker feed (Zerodha Kite
Connect, Upstox, AliceBlue, etc.) -- there is no free/anonymous way to get
it. So this provider generates a *statistically realistic* synthetic feed
that:

  * Behaves like a random walk with regime switching (trending vs choppy),
    so SMMA(20)/SMMA(120) crossovers occur naturally.
  * Deliberately correlates LTQ (trade size) bursts with genuine trend
    continuation, and keeps LTQ flat during choppy/whipsaw regimes -- this
    is exactly the hypothesis the assignment asks you to test ("profitable
    trades are often accompanied by a sudden increase in LTQ in the
    direction of the trade"), which makes the ML model in ml/model.py
    something that can genuinely learn a signal, not fit noise.
  * Produces valid bid/ask depth with quantities that occasionally clear
    the liquidity filter (>10,00,000 both sides), so the screener has
    real matches to show.

Swap this out for data_providers/kite_provider.py to go live -- the rest
of the codebase (screener, aggregator, indicators, ML, dashboard) doesn't
change at all.
"""

import random
import threading
import time
from datetime import datetime
from typing import Callable, Dict, List

from ..tick import Tick
from .base import BaseDataProvider
from .. import config


class _VirtualClock:
    """A fake clock for fast, deterministic bootstrap training.

    advance(seconds) moves it forward without touching real wall time,
    so minute-based rolling windows behave the same whether ticks are
    fed once a second (live) or as fast as the CPU allows (bootstrap).
    """

    def __init__(self, start=None):
        self._t = start or datetime.now()

    def now(self):
        return self._t

    def advance(self, seconds: float):
        from datetime import timedelta
        self._t += timedelta(seconds=seconds)


class _SymbolState:
    """Hidden simulation state for one symbol (not exposed to the pipeline)."""

    def __init__(self, symbol: str, base_price: float):
        self.symbol = symbol
        self.price = base_price
        self.volume = random.randint(200_000, 2_000_000)
        self.regime = random.choice(["trend_up", "trend_down", "choppy"])
        self.regime_ticks_left = random.randint(40, 150)
        # baseline liquidity profile per symbol (some stocks are just more liquid)
        self.liquidity_factor = random.uniform(0.4, 2.5)

    def maybe_switch_regime(self):
        self.regime_ticks_left -= 1
        if self.regime_ticks_left <= 0:
            self.regime = random.choices(
                ["trend_up", "trend_down", "choppy"], weights=[0.3, 0.3, 0.4]
            )[0]
            self.regime_ticks_left = random.randint(40, 150)

    def step(self, now=None):
        self.maybe_switch_regime()

        if self.regime == "trend_up":
            drift = random.uniform(0.02, 0.12)
            noise = random.gauss(0, 0.15)
            ltq_boost = random.uniform(1.5, 4.0)  # institutional-style bursts
        elif self.regime == "trend_down":
            drift = -random.uniform(0.02, 0.12)
            noise = random.gauss(0, 0.15)
            ltq_boost = random.uniform(1.5, 4.0)
        else:  # choppy
            drift = 0.0
            noise = random.gauss(0, 0.25)
            ltq_boost = random.uniform(0.7, 1.2)  # no real conviction -> whipsaw

        self.price = max(1.0, self.price + drift + noise)

        base_ltq = int(random.uniform(500, 4000) * self.liquidity_factor * ltq_boost)
        self.volume += base_ltq

        spread = max(0.05, self.price * 0.0008)
        bid_price = round(self.price - spread / 2, 2)
        ask_price = round(self.price + spread / 2, 2)

        depth_base = random.uniform(150_000, 900_000) * self.liquidity_factor
        # every so often let depth clear the 10,00,000 liquidity filter on both sides
        if random.random() < 0.18:
            depth_base *= random.uniform(1.3, 3.0)
        bid_qty = int(depth_base * random.uniform(0.8, 1.2))
        ask_qty = int(depth_base * random.uniform(0.8, 1.2))

        return Tick(
            symbol=self.symbol,
            timestamp=now or datetime.now(),
            ltp=round(self.price, 2),
            ltq=base_ltq,
            volume=self.volume,
            bid_price=bid_price,
            bid_qty=bid_qty,
            ask_price=ask_price,
            ask_qty=ask_qty,
        )


class SimulatedDataProvider(BaseDataProvider):
    def __init__(self, symbols: List[str] = None, tick_interval_sec: float = None,
                 clock: "_VirtualClock" = None):
        self._symbols = symbols or list(config.DEFAULT_SYMBOLS)
        self._interval = tick_interval_sec or config.TICK_INTERVAL_SEC
        self._states: Dict[str, _SymbolState] = {
            sym: _SymbolState(sym, base_price=random.uniform(35, 480))
            for sym in self._symbols
        }
        self._thread = None
        self._running = False
        # In live mode (interval > 0) real wall-clock time IS the market
        # clock, so timestamps come from datetime.now(). In fast bootstrap
        # mode (interval == 0, see train_model.py) wall-clock barely moves
        # between ticks, which would silently break every minute-based
        # rolling window (ETQ, avg price, LTQ burst ratio). A VirtualClock
        # advances one simulated second per tick instead, so those windows
        # behave exactly as they would in live trading regardless of how
        # fast the bootstrap loop actually runs.
        self._clock = clock

    def get_symbols(self) -> List[str]:
        return list(self._symbols)

    def step_all_sync(self, on_tick: Callable[[Tick], None]) -> None:
        """Advance every symbol by exactly one tick, synchronously, no
        sleeping, no thread. Used by train_model.py to bootstrap a model
        fast; the live start() below uses this internally per round too.
        """
        now = self._clock.now() if self._clock else None
        for sym in self._symbols:
            on_tick(self._states[sym].step(now=now))
        if self._clock:
            self._clock.advance(self._interval if self._interval else 1.0)

    def start(self, on_tick: Callable[[Tick], None]) -> None:
        if self._running:
            return
        self._running = True

        def _run():
            while self._running:
                self.step_all_sync(on_tick)
                time.sleep(self._interval)

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
