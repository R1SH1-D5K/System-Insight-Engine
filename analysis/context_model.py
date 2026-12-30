"""
Context-Aware Anomaly Models.

Maintains separate IsolationForest models for different time contexts
(weekday_day, weekday_night, weekend) so that baselines are appropriate
for each usage period.
"""

from __future__ import annotations

import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from config import MODELS_DIR as _MODELS_DIR

try:
    from sklearn.ensemble import IsolationForest
except ImportError:  # pragma: no cover
    IsolationForest = None  # type: ignore[misc,assignment]

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None  # type: ignore[assignment]


logger = logging.getLogger("system_insight_engine")


CONTEXTS = ("weekday_day", "weekday_night", "weekend")

# Feature columns used for training / prediction
_FEATURE_KEYS = ("cpu_percent", "ram_percent", "gpu_percent", "process_count")


def _classify_context(ts: datetime) -> str:
    """Return the context label for a given timestamp.

    Rules
    -----
    - Weekend: Saturday (5) or Sunday (6).
    - Weekday day: Monday–Friday 07:00–21:59.
    - Weekday night: Monday–Friday outside 07:00–22:00.
    """
    if ts.weekday() >= 5:
        return "weekend"
    if 7 <= ts.hour < 22:
        return "weekday_day"
    return "weekday_night"


def _row_to_features(row: Dict) -> List[float]:
    """Convert a metrics dict to a feature vector."""
    return [
        float(row.get("cpu_percent") or 0.0),
        float(row.get("ram_percent") or 0.0),
        float(row.get("gpu_percent") or 0.0),
        float(row.get("process_count") or 0),
    ]


class ContextManager:
    """Train and serve per-context IsolationForest models."""

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = 0.02,
        random_state: int = 42,
        min_rows: int = 50,
    ) -> None:
        if IsolationForest is None:
            raise ImportError("scikit-learn is required for ContextManager")
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.min_rows = min_rows

        # context_name -> fitted IsolationForest
        self.models: Dict[str, IsolationForest] = {}  # type: ignore[assignment]
        self._load_models()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_model_for_timestamp(
        self, ts: datetime,
    ) -> Optional[IsolationForest]:  # type: ignore[return]
        """Return the trained model applicable to *ts*, or ``None``."""
        ctx = _classify_context(ts)
        return self.models.get(ctx)

    def get_context_for_timestamp(self, ts: datetime) -> str:
        """Return the context label for *ts*."""
        return _classify_context(ts)

    def retrain_models(self, all_rows: List[Dict]) -> Dict[str, int]:
        """(Re-)train one IsolationForest per context using *all_rows*.

        Returns a dict mapping context name → number of training rows used.
        """
        buckets: Dict[str, List[List[float]]] = {c: [] for c in CONTEXTS}

        for r in all_rows:
            try:
                ts = datetime.fromisoformat(r["timestamp"])
            except Exception:
                continue
            ctx = _classify_context(ts)
            buckets[ctx].append(_row_to_features(r))

        counts: Dict[str, int] = {}
        for ctx in CONTEXTS:
            data = buckets[ctx]
            counts[ctx] = len(data)
            if len(data) < self.min_rows:
                logger.info(
                    "Context '%s': only %d rows (need %d) — skipping training.",
                    ctx, len(data), self.min_rows,
                )
                continue
            X = np.array(data, dtype=float)
            model = IsolationForest(
                n_estimators=self.n_estimators,
                contamination=self.contamination,
                random_state=self.random_state,
            )
            model.fit(X)
            self.models[ctx] = model
            logger.info("Context '%s': trained on %d rows.", ctx, len(data))

        self._save_models()
        return counts

    def predict(self, row: Dict, ts: Optional[datetime] = None) -> Optional[float]:
        """Return the IsolationForest anomaly *score* for *row*.

        The raw ``decision_function`` output is returned (negative = more
        anomalous).  Returns ``None`` when no model is available for the
        context.
        """
        if ts is None:
            try:
                ts = datetime.fromisoformat(row["timestamp"])
            except Exception:
                ts = datetime.now()
        model = self.get_model_for_timestamp(ts)
        if model is None:
            return None
        X = np.array([_row_to_features(row)], dtype=float)
        return float(model.decision_function(X)[0])

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _model_path(self, ctx: str) -> Path:
        return _MODELS_DIR / f"context_{ctx}.joblib"

    def _save_models(self) -> None:
        if joblib is None:
            return
        for ctx, model in self.models.items():
            try:
                joblib.dump(model, self._model_path(ctx))
            except Exception as exc:
                logger.warning("Failed to save model for '%s': %s", ctx, exc)

    def _load_models(self) -> None:
        if joblib is None:
            return
        for ctx in CONTEXTS:
            path = self._model_path(ctx)
            if path.exists():
                try:
                    # sklearn only warns when a model was saved by another
                    # version; such a model can misbehave, so retrain instead.
                    with warnings.catch_warnings():
                        warnings.simplefilter("error")
                        self.models[ctx] = joblib.load(path)
                    logger.info("Loaded model for context '%s'.", ctx)
                except Exception as exc:
                    logger.warning(
                        "Failed to load model for '%s': %s", ctx, exc
                    )


__all__ = ["ContextManager", "CONTEXTS"]
