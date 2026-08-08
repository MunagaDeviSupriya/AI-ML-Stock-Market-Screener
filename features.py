"""
Feature engineering for the SMMA-crossover accept/avoid model.

Core hypothesis under test (per the assignment): profitable trades are
often accompanied by a sudden increase in LTQ in the direction of the
trade. We operationalize that plus a handful of complementary
quantitative features:

  ltq_burst_ratio   avg(LTQ, last 2 min) / avg(LTQ, last 5 min)
                     > 1 => trade sizes accelerating right now
  volume_ratio      ETQ(last 5 min) / ETQ(last 20 min), normalized by time
                     => is participation accelerating, not just steady
  smma_gap_pct      (SMMA20 - SMMA120) / SMMA120 * 100
                     => how decisive the crossover is (whipsaws tend to
                        happen with a near-zero gap)
  price_vs_avg20    (LTP - avg_price_20min) / avg_price_20min * 100
                     => is price already extended vs its own recent mean
  direction_sign    +1 for BUY, -1 for SELL (lets one model handle both
                     directions symmetrically)
"""

from typing import Dict


FEATURE_NAMES = [
    "ltq_burst_ratio",
    "volume_ratio",
    "smma_gap_pct",
    "price_vs_avg20",
    "direction_sign",
]


def build_features(direction: str, ltp: float, smma_fast: float, smma_slow: float,
                    etq_5: int, etq_20: int, avg_price_20: float,
                    ltq_burst_ratio: float) -> Dict[str, float]:
    volume_ratio = 0.0
    if etq_20 > 0:
        # normalize both to a "per-minute" rate before comparing
        volume_ratio = (etq_5 / 5.0) / (etq_20 / 20.0)

    smma_gap_pct = 0.0
    if smma_slow:
        smma_gap_pct = (smma_fast - smma_slow) / smma_slow * 100.0

    price_vs_avg20 = 0.0
    if avg_price_20:
        price_vs_avg20 = (ltp - avg_price_20) / avg_price_20 * 100.0

    return {
        "ltq_burst_ratio": ltq_burst_ratio,
        "volume_ratio": volume_ratio,
        "smma_gap_pct": smma_gap_pct,
        "price_vs_avg20": price_vs_avg20,
        "direction_sign": 1.0 if direction == "BUY" else -1.0,
    }


def to_vector(features: Dict[str, float]):
    return [features[name] for name in FEATURE_NAMES]
