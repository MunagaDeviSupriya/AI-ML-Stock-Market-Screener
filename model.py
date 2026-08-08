"""
Crossover quality classifier.

Uses a RandomForestClassifier (robust to feature scale differences, gives
usable feature importances for the "why accept/reject" explanation, and
trains fine on a few hundred-to-thousand labeled crossovers -- no GPU or
huge dataset needed, which fits the streaming/paper-trade labeling setup
in trade_tracker.py).

Falls back to a transparent rule-based heuristic (same LTQ-burst logic,
just thresholded instead of learned) whenever no trained model is on
disk yet or scikit-learn isn't installed -- so the "AI/ML analysis"
requirement is always satisfiable in a live demo even before enough
trades have accumulated to train on.
"""

import os
from typing import Dict, List, Tuple

from .features import FEATURE_NAMES, to_vector
from .. import config


class CrossoverModel:
    def __init__(self):
        self._sk_model = None
        self._load()

    # -------------------------------------------------------------- load/save
    def _load(self):
        if not os.path.exists(config.MODEL_PATH):
            return
        try:
            import joblib
            self._sk_model = joblib.load(config.MODEL_PATH)
        except Exception:
            self._sk_model = None

    def save(self):
        os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
        import joblib
        joblib.dump(self._sk_model, config.MODEL_PATH)

    @property
    def is_trained(self) -> bool:
        return self._sk_model is not None

    # -------------------------------------------------------------- training
    def train(self, X: List[List[float]], y: List[int]) -> Dict:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, roc_auc_score

        if len(set(y)) < 2 or len(y) < 20:
            raise ValueError(
                f"Not enough labeled trades to train yet ({len(y)} available, "
                "need >=20 with both outcomes present). Let the simulator run "
                "longer, or run train_model.py's synthetic bootstrap."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced",
        )
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        proba = clf.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "n_train": len(y_train),
            "n_test": len(y_test),
        }
        try:
            metrics["auc"] = roc_auc_score(y_test, proba)
        except ValueError:
            metrics["auc"] = None

        self._sk_model = clf
        return metrics

    # -------------------------------------------------------------- inference
    def predict(self, features: Dict[str, float]) -> Tuple[str, float, str]:
        """Returns (decision, confidence, explanation).

        decision is "ACCEPT" or "AVOID". confidence is P(profitable) in
        [0,1] either from the trained model or the heuristic fallback.
        """
        vec = to_vector(features)

        if self._sk_model is not None:
            proba = self._sk_model.predict_proba([vec])[0][1]
            decision = "ACCEPT" if proba >= 0.5 else "AVOID"
            explanation = self._explain_ml(features, proba)
            return decision, float(proba), explanation

        return self._heuristic(features)

    def _explain_ml(self, features: Dict[str, float], proba: float) -> str:
        importances = getattr(self._sk_model, "feature_importances_", None)
        if importances is None:
            return f"Model confidence {proba:.0%}."
        ranked = sorted(zip(FEATURE_NAMES, importances), key=lambda kv: -kv[1])
        top = ranked[0][0]
        readable = {
            "ltq_burst_ratio": f"LTQ burst ratio is {features['ltq_burst_ratio']:.2f}x "
                                "(recent vs baseline trade size)",
            "volume_ratio": f"traded-volume acceleration is {features['volume_ratio']:.2f}x",
            "smma_gap_pct": f"SMMA gap is {features['smma_gap_pct']:.2f}% "
                             "(crossover decisiveness)",
            "price_vs_avg20": f"price is {features['price_vs_avg20']:.2f}% vs its 20-min average",
            "direction_sign": "trade direction",
        }
        return (f"Model confidence {proba:.0%} in this outcome, driven mainly by "
                f"{readable.get(top, top)}.")

    def _heuristic(self, features: Dict[str, float]) -> Tuple[str, float, str]:
        """Transparent rule-based fallback, same hypothesis as the ML model:
        LTQ burst + reasonably decisive SMMA gap => accept."""
        burst = features["ltq_burst_ratio"]
        gap = abs(features["smma_gap_pct"])

        score = 0.5
        score += min(0.25, max(-0.25, (burst - 1.0) * 0.2))
        score += min(0.15, max(-0.15, (gap - 0.3) * 0.1))
        score = max(0.02, min(0.98, score))

        decision = "ACCEPT" if score >= 0.5 else "AVOID"
        explanation = (
            f"[Heuristic fallback -- model not yet trained] LTQ burst ratio "
            f"{burst:.2f}x and SMMA gap {gap:.2f}% "
            f"{'support' if decision == 'ACCEPT' else 'do not support'} this "
            f"crossover; a sudden LTQ increase in the trade direction is the "
            f"strongest signal we look for."
        )
        return decision, score, explanation
