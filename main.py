"""
Entry point.

Usage:
    python -m nse_screener.main
    python -m nse_screener.main --source simulated
    python -m nse_screener.main --source yfinance
    python -m nse_screener.main --source kite

`simulated` needs no setup and is the default -- it's what the packaged
.exe should ship with for the screen-recording demo, since it doesn't
depend on any credentials, network access, or market hours.
"""

import argparse

from . import config
from .dashboard import run_dashboard


def main():
    parser = argparse.ArgumentParser(description="AI/ML NSE Stock Screener & Analysis System")
    parser.add_argument(
        "--source", choices=["simulated", "yfinance", "kite"],
        default=config.DATA_SOURCE,
        help="Data source to stream from (default: %(default)s)",
    )
    parser.add_argument(
        "--symbols", nargs="*", default=None,
        help="Override the default symbol universe, e.g. --symbols TATAPOWER IDEA SAIL",
    )
    args = parser.parse_args()

    run_dashboard(symbols=args.symbols, source=args.source)


if __name__ == "__main__":
    main()
