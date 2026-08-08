"""
Real, full-depth NSE data via Zerodha Kite Connect.

This is the provider to use for genuinely live Level-1 market depth
(bid/ask price + quantity) and true LTQ tick-by-tick data, matching
everything the assignment spec asks for.

Requirements (all outside this codebase, on purpose -- never hard-code
secrets in source you might submit or commit):
    pip install kiteconnect

    Set these environment variables before running:
        KITE_API_KEY
        KITE_ACCESS_TOKEN      (obtained via the Kite Connect login flow --
                                 see https://kite.trade/docs/connect/v3/user/#login-flow)

    A KITE_API_KEY / KITE_API_SECRET pair requires an active Kite Connect
    subscription (paid, per Zerodha's developer console) -- this is the
    real-world constraint for any NSE Level-1 depth feed, not something
    this codebase can work around.

Usage:
    from nse_screener.data_providers.kite_provider import KiteDataProvider
    provider = KiteDataProvider(symbols=["TATAPOWER", "IDEA", ...])
    provider.start(on_tick=my_callback)

Before submitting/sharing this project: double-check KITE_API_KEY and
KITE_ACCESS_TOKEN are not baked into any file, .env committed, or
screen-recording. They belong only in your local environment / secrets
manager.
"""

import os
import threading
from datetime import datetime
from typing import Callable, Dict, List

from ..tick import Tick
from .base import BaseDataProvider


class KiteDataProvider(BaseDataProvider):
    def __init__(self, symbols: List[str], exchange: str = "NSE"):
        self._symbols = symbols
        self._exchange = exchange
        self._kite = None
        self._kws = None
        self._token_to_symbol: Dict[int, str] = {}
        self._running = False

    def get_symbols(self) -> List[str]:
        return list(self._symbols)

    def _resolve_instrument_tokens(self, kite):
        """Map trading symbols -> instrument_token via the instruments dump."""
        instruments = kite.instruments(self._exchange)
        by_symbol = {i["tradingsymbol"]: i for i in instruments}
        tokens = {}
        for sym in self._symbols:
            inst = by_symbol.get(sym)
            if inst:
                tokens[inst["instrument_token"]] = sym
        return tokens

    def start(self, on_tick: Callable[[Tick], None]) -> None:
        try:
            from kiteconnect import KiteConnect, KiteTicker
        except ImportError as e:
            raise RuntimeError(
                "kiteconnect is not installed. Run: pip install kiteconnect"
            ) from e

        api_key = os.environ.get("KITE_API_KEY")
        access_token = os.environ.get("KITE_ACCESS_TOKEN")
        if not api_key or not access_token:
            raise RuntimeError(
                "Set KITE_API_KEY and KITE_ACCESS_TOKEN environment variables "
                "before starting KiteDataProvider. See module docstring."
            )

        self._kite = KiteConnect(api_key=api_key)
        self._kite.set_access_token(access_token)
        self._token_to_symbol = self._resolve_instrument_tokens(self._kite)

        self._kws = KiteTicker(api_key, access_token)

        def _on_ticks(ws, ticks):
            for t in ticks:
                sym = self._token_to_symbol.get(t.get("instrument_token"))
                if not sym:
                    continue
                depth = t.get("depth", {})
                best_bid = (depth.get("buy") or [{}])[0]
                best_ask = (depth.get("sell") or [{}])[0]
                on_tick(Tick(
                    symbol=sym,
                    timestamp=t.get("exchange_timestamp") or datetime.now(),
                    ltp=float(t.get("last_price", 0)),
                    ltq=int(t.get("last_traded_quantity", 0)),
                    volume=int(t.get("volume_traded", 0)),
                    bid_price=float(best_bid.get("price", 0)),
                    bid_qty=int(best_bid.get("quantity", 0)),
                    ask_price=float(best_ask.get("price", 0)),
                    ask_qty=int(best_ask.get("quantity", 0)),
                ))

        def _on_connect(ws, response):
            tokens = list(self._token_to_symbol.keys())
            ws.subscribe(tokens)
            ws.set_mode(ws.MODE_FULL, tokens)  # MODE_FULL includes market depth

        self._kws.on_ticks = _on_ticks
        self._kws.on_connect = _on_connect
        self._running = True

        # KiteTicker.connect(threaded=True) runs the websocket on a background thread
        self._kws.connect(threaded=True)

    def stop(self) -> None:
        self._running = False
        if self._kws:
            self._kws.close()
