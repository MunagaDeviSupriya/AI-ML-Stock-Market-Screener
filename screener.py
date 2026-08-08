"""Requirement 1 & 2: price-range screening and liquidity filtering."""

from .tick import Tick
from . import config


def passes_price_filter(tick: Tick) -> bool:
    return config.LTP_MIN <= tick.ltp <= config.LTP_MAX


def passes_liquidity_filter(tick: Tick) -> bool:
    return tick.bid_qty > config.MIN_BID_QTY and tick.ask_qty > config.MIN_ASK_QTY


def passes_screen(tick: Tick) -> bool:
    return passes_price_filter(tick) and passes_liquidity_filter(tick)
