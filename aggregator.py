"""Rolling time-window aggregation per symbol.

Maintains a short history of ticks so we can answer, at any moment:
  - total quantity traded in the last N minutes (ETQ)
  - average LTP over the last N minutes
  - average LTQ over short vs long windows (for the ML feature)

This uses a deque of (timestamp, ltp, ltq) and trims entries older than
the largest window on every update, so cost stays O(window size), not
O(all history).
"""

from collections import deque
from datetime import timedelta
from typing import Deque, Tuple

from .tick import Tick
from . import config


class RollingWindowAggregator:
    def __init__(self):
        self._max_window_min = max(config.ETQ_WINDOWS_MIN + config.AVG_PRICE_WINDOWS_MIN
                                    + [config.LTQ_LONG_WINDOW_MIN])
        self._history: Deque[Tuple] = deque()  # (timestamp, ltp, ltq)

    def add_tick(self, tick: Tick):
        self._history.append((tick.timestamp, tick.ltp, tick.ltq))
        cutoff = tick.timestamp - timedelta(minutes=self._max_window_min)
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    def _window_slice(self, now, minutes: int):
        cutoff = now - timedelta(minutes=minutes)
        return [row for row in self._history if row[0] >= cutoff]

    def etq(self, now, minutes: int) -> int:
        """Total quantity executed in the last `minutes` minutes."""
        return sum(row[2] for row in self._window_slice(now, minutes))

    def avg_price(self, now, minutes: int) -> float:
        rows = self._window_slice(now, minutes)
        if not rows:
            return 0.0
        return sum(row[1] for row in rows) / len(rows)

    def avg_ltq(self, now, minutes: int) -> float:
        rows = self._window_slice(now, minutes)
        if not rows:
            return 0.0
        return sum(row[2] for row in rows) / len(rows)

    def ltq_burst_ratio(self, now) -> float:
        """avg LTQ over the short window / avg LTQ over the long window.

        > 1 means recent trade sizes are picking up relative to the
        slightly longer baseline -- this is the core feature the
        assignment asks us to test as a predictor of trade quality.
        """
        long_avg = self.avg_ltq(now, config.LTQ_LONG_WINDOW_MIN)
        if long_avg <= 0:
            return 1.0
        short_avg = self.avg_ltq(now, config.LTQ_SHORT_WINDOW_MIN)
        return short_avg / long_avg
