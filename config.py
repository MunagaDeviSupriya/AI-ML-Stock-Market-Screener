"""
Central configuration for the AI/ML NSE Screener.

Nothing sensitive lives here. Broker credentials (if you wire up a real
provider) must be supplied via environment variables -- see
data_providers/kite_provider.py -- never hard-coded and never committed.
"""

import os

# --------------------------------------------------------------------------
# Data source selection
# --------------------------------------------------------------------------
# "simulated" -> synthetic but statistically realistic tick generator.
#                Runs with zero setup, zero credentials, deterministic enough
#                to demo screening + dashboard + ML end to end.
# "kite"      -> real NSE data via Zerodha Kite Connect (requires API key +
#                access token in environment variables). See kite_provider.py.
DATA_SOURCE = os.environ.get("NSE_SCREENER_SOURCE", "simulated")

# --------------------------------------------------------------------------
# Screening thresholds (Requirement 1 & 2)
# --------------------------------------------------------------------------
LTP_MIN = 30.0
LTP_MAX = 500.0

MIN_BID_QTY = 1_000_000   # 10,00,000
MIN_ASK_QTY = 1_000_000   # 10,00,000

# --------------------------------------------------------------------------
# Technical indicator windows (Requirement 3)
# --------------------------------------------------------------------------
SMMA_FAST_PERIOD = 20
SMMA_SLOW_PERIOD = 120

# --------------------------------------------------------------------------
# Rolling windows for ETQ / average price (Requirement 4 & 5)
# --------------------------------------------------------------------------
ETQ_WINDOWS_MIN = [5, 20, 60]
AVG_PRICE_WINDOWS_MIN = [20, 60]

# --------------------------------------------------------------------------
# ML feature windows (LTQ burst detection)
# --------------------------------------------------------------------------
LTQ_SHORT_WINDOW_MIN = 2
LTQ_LONG_WINDOW_MIN = 5

# --------------------------------------------------------------------------
# Dashboard
# --------------------------------------------------------------------------
DASHBOARD_REFRESH_MS = 1000          # UI redraw cadence
TICK_INTERVAL_SEC = 1.0              # simulated market tick cadence

# --------------------------------------------------------------------------
# Universe (used by the simulated provider; for kite_provider this can be
# replaced with a full NSE instrument dump filtered to EQ series)
# --------------------------------------------------------------------------
DEFAULT_SYMBOLS = [
    "TATAPOWER", "IDEA", "YESBANK", "SUZLON", "IDFCFIRSTB", "PNB",
    "BANKBARODA", "GAIL", "NHPC", "IRFC", "SAIL", "NATIONALUM",
    "HINDCOPPER", "RVNL", "IOB", "UCOBANK", "BHEL", "IRCTC",
    "RECLTD", "PFC", "ZOMATO", "TATASTEEL", "ONGC", "COALINDIA",
]

# --------------------------------------------------------------------------
# Model artifact path
# --------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "crossover_model.joblib")
