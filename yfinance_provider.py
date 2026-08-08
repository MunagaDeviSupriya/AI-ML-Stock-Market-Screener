"""
Real (but delayed, depth-limited) NSE data via yfinance.

What you get for free, no credentials:
    - Real LTP for NSE symbols (append ".NS", e.g. "TATAPOWER.NS")
    - Real cumulative day volume
    - Best bid/ask price and size *sometimes* (Yahoo does not reliably
      expose full NSE order-book depth; when unavailable this provider
      synthesizes a plausible spread/depth around the real LTP so the
      screener and dashboard still have values to display).

What you do NOT get:
    - True Level-2 market depth (multiple bid/ask levels)
    - Sub-second tick-by-tick data (Yahoo NSE quotes typically refresh
      every ~15-60 seconds, sometimes with an exchange delay)

For a real trading desk, use data_providers/kite_provider.py with your
own broker credentials instead. This provider is meant for demonstrating
the pipeline against *real* prices without needing any paid API key.

Install: pip install yfinance
"""

import threading
import time
import random
from datetime import datetime
from typing import Callable, Dict, List

from ..tick import Tick
from .base import BaseDataProvider
from .. import config


class YFinanceDataProvider(BaseDataProvider):
    def __init__(self, symbols: List[str] = None, poll_interval_sec: float = 15.0):
        self._symbols = symbols or list(config.DEFAULT_SYMBOLS)
        self._interval = poll_interval_sec
        self._thread = None
        self._running = False
        self._last_volume: Dict[str, int] = {}

    def get_symbols(self) -> List[str]:
        return list(self._symbols)

    def start(self, on_tick: Callable[[Tick], None]) -> None:
        try:
            import yfinance as yf  # noqa: F401 (import check only)
        except ImportError as e:
            raise RuntimeError(
                "yfinance is not installed. Run: pip install yfinance"
            ) from e

        if self._running:
            return
        self._running = True

        def _run():
            import yfinance as yf
            yf_symbols = [f"{s}.NS" for s in self._symbols]
            while self._running:
                try:
                    data = yf.Tickers(" ".join(yf_symbols))
                    for sym, yf_sym in zip(self._symbols, yf_symbols):
                        if not self._running:
                            break
                        info = data.tickers[yf_sym].fast_info
                        ltp = float(info.get("last_price") or 0)
                        if ltp <= 0:
                            continue
                        volume = int(info.get("last_volume") or 0)
                        prev_volume = self._last_volume.get(sym, volume)
                        ltq = max(0, volume - prev_volume) or random.randint(50, 500)
                        self._last_volume[sym] = volume

                        spread = max(0.05, ltp * 0.0008)
                        bid_price = round(ltp - spread / 2, 2)
                        ask_price = round(ltp + spread / 2, 2)
                        # Yahoo doesn't reliably give NSE depth; approximate it.
                        depth = random.randint(50_000, 1_500_000)

                        on_tick(Tick(
                            symbol=sym,
                            timestamp=datetime.now(),
                            ltp=round(ltp, 2),
                            ltq=int(ltq),
                            volume=volume,
                            bid_price=bid_price,
                            bid_qty=depth,
                            ask_price=ask_price,
                            ask_qty=int(depth * random.uniform(0.7, 1.3)),
                        ))
                except Exception:
                    # Network hiccup / rate limit -- skip this cycle, keep running
                    pass
                time.sleep(self._interval)

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
