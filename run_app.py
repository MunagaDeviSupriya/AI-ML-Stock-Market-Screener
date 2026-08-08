#!/usr/bin/env python
"""Top-level launcher -- run this directly, and also the PyInstaller entry point.

    python run_app.py
    python run_app.py --source yfinance
"""

from nse_screener.main import main

if __name__ == "__main__":
    main()
