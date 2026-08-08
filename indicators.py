"""SMMA (Smoothed Moving Average) and crossover detection.

SMMA formula (Wilder's smoothing):
    First value  = simple average of the first `period` prices
    Subsequent   = (prev_smma * (period - 1) + price) / period
"""

from collections import deque
from typing import Optional


class SMMA:
    """Incremental (streaming) SMMA calculator for one instrument."""

    def __init__(self, period: int):
        self.period = period
        self._seed_buffer = deque(maxlen=period)
        self.value: Optional[float] = None

    def update(self, price: float) -> Optional[float]:
        if self.value is None:
            self._seed_buffer.append(price)
            if len(self._seed_buffer) == self.period:
                self.value = sum(self._seed_buffer) / self.period
            return self.value

        self.value = (self.value * (self.period - 1) + price) / self.period
        return self.value

    @property
    def ready(self) -> bool:
        return self.value is not None


class CrossoverDetector:
    """Tracks SMMA(fast) vs SMMA(slow) and reports crossover events.

    Returns "BUY" when fast crosses above slow, "SELL" when fast crosses
    below slow, and None otherwise. Requires both SMMAs to be ready and at
    least one prior comparison to know the previous relative position.
    """

    def __init__(self):
        self._prev_relation: Optional[str] = None  # "above" | "below"

    def check(self, fast_value: float, slow_value: float) -> Optional[str]:
        if fast_value is None or slow_value is None:
            return None

        relation = "above" if fast_value > slow_value else "below"
        signal = None

        if self._prev_relation is not None and relation != self._prev_relation:
            signal = "BUY" if relation == "above" else "SELL"

        self._prev_relation = relation
        return signal
