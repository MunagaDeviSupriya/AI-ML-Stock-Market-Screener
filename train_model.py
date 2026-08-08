#!/usr/bin/env python
"""
Bootstraps a trained crossover-quality model before you ever open the
dashboard, so the "AI/ML analysis" panel shows real model predictions
(with feature-importance-based explanations) from tick one, instead of
the rule-based fallback.

It does this by running the SAME simulated provider used by the live
app, but with the sleep removed, feeding tens of thousands of ticks
through the SAME engine (screener + indicators + trade tracker) to
accumulate closed, labeled paper trades, then training on them.

If you point the live app at a real feed (yfinance/kite) instead, the
model keeps learning online too -- engine.retrain_if_ready() is called
periodically by the dashboard as real trades close.

Usage:
    python train_model.py                  # ~20,000 simulated ticks
    python train_model.py --ticks 50000
"""

import argparse

from nse_screener import config
from nse_screener.data_providers.simulated import SimulatedDataProvider, _VirtualClock
from nse_screener.engine import ScreenerEngine


def bootstrap(n_ticks: int, symbols=None):
    symbols = symbols or config.DEFAULT_SYMBOLS
    # 1 simulated second per round, regardless of how fast this loop
    # actually runs -- see the VirtualClock note in simulated.py.
    provider = SimulatedDataProvider(symbols=symbols, tick_interval_sec=1.0,
                                      clock=_VirtualClock())
    engine = ScreenerEngine(symbols=symbols)

    produced = 0

    def _feed_one_round():
        nonlocal produced

        def _handle(tick):
            nonlocal produced
            engine.on_tick(tick)
            produced += 1

        provider.step_all_sync(_handle)

    while produced < n_ticks:
        _feed_one_round()

    n_trades = len(engine.trade_tracker.closed_trades)
    print(f"Simulated {produced} ticks across {len(symbols)} symbols "
          f"-> {n_trades} closed, labeled paper trades.")

    if n_trades < 20:
        print("Not enough labeled trades yet -- increase --ticks and rerun.")
        return

    metrics = engine.retrain_if_ready()
    if metrics is None:
        print("Training did not run (need >=20 trades with both outcomes present).")
        return

    print("Model trained and saved to", config.MODEL_PATH)
    print(f"  train size: {metrics['n_train']}  test size: {metrics['n_test']}")
    print(f"  hold-out accuracy: {metrics['accuracy']:.1%}")
    if metrics.get("auc") is not None:
        print(f"  hold-out ROC-AUC:  {metrics['auc']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap-train the crossover ML model")
    parser.add_argument("--ticks", type=int, default=20000)
    args = parser.parse_args()
    bootstrap(args.ticks)
