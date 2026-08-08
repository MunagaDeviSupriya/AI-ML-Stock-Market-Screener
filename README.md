# AI/ML NSE Stock Screening & Analysis System

A Python application that screens NSE stocks by price/liquidity, computes
SMMA(20)/SMMA(120) with crossover detection, tracks rolling ETQ and average
price windows, shows live market depth, runs everything in an auto-refreshing
dashboard, and uses a trained ML model to call each SMMA crossover as
**ACCEPT** or **AVOID** with a confidence score and a plain-language reason.

## A note on data, up front

True NSE Level-1 market depth (real bid/ask quantities) and tick-by-tick LTQ
are only available through an **authenticated, paid broker feed** — Zerodha
Kite Connect, Upstox, AliceBlue, etc. There's no free/anonymous way around
that; it's a real-world constraint, not a limitation of this codebase. So the
app ships with three interchangeable data providers behind one interface:

| Provider | Command | What you get | Setup |
|---|---|---|---|
| `simulated` (default) | `--source simulated` | Statistically realistic synthetic feed: random-walk prices with regime switching, so screening/liquidity/crossovers/ML all have real matches to show | none — runs instantly |
| `yfinance` | `--source yfinance` | **Real** NSE last-traded prices (delayed ~15–60s), real cumulative volume; depth is approximated since Yahoo doesn't expose full NSE order book | `pip install yfinance`, free |
| `kite` | `--source kite` | **Real, full** Level-1 depth + true tick LTQ via Zerodha Kite Connect | `pip install kiteconnect` + your own paid API key/access token (see `nse_screener/data_providers/kite_provider.py`) |

Swapping providers changes **zero** other code — screener, indicators,
aggregator, ML, and dashboard are all provider-agnostic.

For your submission's screen recording, `simulated` is what you want: it
needs no credentials, no market hours, no network, and produces crossovers
and screened rows within seconds so the recording isn't just an empty table.

## Requirement → code map

| Spec requirement | File |
|---|---|
| 1. Price screen (₹30–₹500) | `screener.py` |
| 2. Liquidity filter (bid/ask qty > 10,00,000) | `screener.py` |
| 3. SMMA(20), SMMA(120) | `indicators.py` |
| 4. ETQ over 5/20/60 min | `aggregator.py` |
| 5. Average LTP over 20/60 min | `aggregator.py` |
| 6. Market depth (bid/ask price & qty) | `tick.py`, `dashboard.py` |
| 7. Live auto-refreshing dashboard | `dashboard.py` |
| SMMA crossover detection | `indicators.py` (`CrossoverDetector`) |
| Buy/Sell paper trades, P/L, exit-on-opposite-signal | `trade_tracker.py` |
| LTQ-burst + other quantitative features | `ml/features.py` |
| ML accept/avoid prediction + confidence + explanation | `ml/model.py` |
| Orchestration (ties all of the above together) | `engine.py` |

## Running it

```bash
pip install -r requirements.txt

# optional but recommended: pre-train the model so the AI panel shows
# real predictions from the first tick instead of the heuristic fallback
python train_model.py --ticks 200000

python run_app.py                    # simulated feed, default
python run_app.py --source yfinance  # real delayed NSE prices
python run_app.py --source kite      # real full depth (needs KITE_API_KEY / KITE_ACCESS_TOKEN env vars)
```

## How the ML actually works

The assignment's own hypothesis — *profitable trades are often accompanied
by a sudden increase in LTQ in the direction of the trade* — is exactly what
`ml/features.py` operationalizes as `ltq_burst_ratio` (avg LTQ over the last
2 minutes ÷ avg LTQ over the last 5 minutes), alongside three complementary
features (volume acceleration, SMMA gap decisiveness, price extension vs its
own 20-min average).

Every SMMA crossover opens a paper trade (`trade_tracker.py`); when the
opposite crossover fires, the trade is closed, P/L is computed, and that
becomes one labeled training example (`features -> profitable?`). A
`RandomForestClassifier` (`ml/model.py`) trains on accumulated labeled
trades and is used for live ACCEPT/AVOID calls with a probability and a
feature-importance-driven explanation. Until at least ~20 labeled trades
with both outcomes exist, the app uses a transparent rule-based fallback
built on the same hypothesis, so the AI panel is never empty — and the
dashboard retrains automatically every 60 seconds as more trades close.

Run `python train_model.py --ticks 200000` to see it in isolation: on the
bundled simulated data it reaches roughly **60% hold-out accuracy / 0.63
ROC-AUC** (vs. 50%/0.50 for coin-flip), which is exactly the LTQ-burst signal
the simulator was built to encode — real market data will naturally give you
a real (and different) number.

## Building the .exe

```
pip install pyinstaller
build_exe.bat        # Windows — produces dist\NSE_AI_Screener.exe
./build_exe.sh        # Linux/Mac (for local testing only; PyInstaller can't cross-compile a Windows exe from Linux/Mac)
```

## Before you submit

- `simulated` mode has no credentials anywhere, so it's safe by default.
- If you demoed with `--source kite`, double-check `KITE_API_KEY` and
  `KITE_ACCESS_TOKEN` never got hard-coded into a file, `.env`, or left
  visible in your screen recording — they should only ever live in your
  local environment variables.
- `nse_screener/models/crossover_model.joblib` (if present) is just a
  trained classifier, safe to include.

## Project layout

```
run_app.py                     entry point / PyInstaller target
train_model.py                 offline bootstrap trainer
nse_screener/
  config.py                    thresholds, windows, symbol universe
  tick.py                      shared Tick data structure
  screener.py                  price + liquidity filters (req 1, 2)
  indicators.py                SMMA + crossover detection (req 3)
  aggregator.py                rolling ETQ / avg price / LTQ windows (req 4, 5)
  trade_tracker.py             paper trades, P/L, labeled examples
  engine.py                    orchestration, one row of state per symbol
  dashboard.py                 Tkinter live dashboard (req 7)
  data_providers/
    base.py                    provider interface
    simulated.py                default, zero-setup synthetic feed
    yfinance_provider.py        real delayed LTP, no credentials
    kite_provider.py            real full depth, needs Kite Connect API key
  ml/
    features.py                  feature engineering
    model.py                     RandomForest + rule-based fallback
```
