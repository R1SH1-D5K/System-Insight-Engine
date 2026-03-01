"""
Anomaly Detector — IsolationForest with composite scoring.

Extends the original simple detector with:
  - Normalised IsolationForest score (0–1)
  - Aggregate z-score magnitude from RootCauseAnalyzer
  - Trend risk from the predictive engine
  - Final weighted anomaly_score → severity mapping
  - Automatic persistence of anomalies into the DB
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np

try:
    from sklearn.ensemble import IsolationForest
except ImportError:  # pragma: no cover
    IsolationForest = None  # type: ignore[misc,assignment]

from analysis.root_cause import RootCauseAnalyzer
from analysis.predictive import cpu_risk_score

logger = logging.getLogger("system_insight_engine")

# Import tuneable constants from config
try:
    from config import (
        ANOMALY_WEIGHT_ISO as _W_ISO,
        ANOMALY_WEIGHT_Z as _W_Z,
        ANOMALY_WEIGHT_TREND as _W_TREND,
        ANOMALY_WEIGHT_CONTEXT as _W_CONTEXT,
        SEVERITY_HIGH as _SEV_HIGH,
        SEVERITY_MEDIUM as _SEV_MEDIUM,
        ANOMALY_SCORE_THRESHOLD as _SCORE_THRESHOLD,
        ANOMALY_CONTAMINATION as _DEFAULT_CONTAMINATION,
        ANOMALY_COOLDOWN_SECONDS as _COOLDOWN_SECONDS,
    )
except ImportError:  # pragma: no cover — fallback if config missing
    _W_ISO = 0.40
    _W_Z = 0.25
    _W_TREND = 0.15
    _W_CONTEXT = 0.20
    _SEV_HIGH = 0.80
    _SEV_MEDIUM = 0.50
    _SCORE_THRESHOLD = 0.45
    _DEFAULT_CONTAMINATION = 0.02
    _COOLDOWN_SECONDS = 120

# Weights applied to noisy / bimodal metrics in the z-aggregate.
# Process count is very noisy; GPU is bimodal (idle vs active) so moderate
# utilisation (60-70%) shouldn't dominate the score when the GPU baseline
# was trained on mostly-idle data.
_PROC_WEIGHT = 0.2
_GPU_WEIGHT = 0.4


class AnomalyDetector:
    """Anomaly detector backed by IsolationForest with composite scoring.

    Usage::

        detector = AnomalyDetector()
        detector.train(historical_rows)
        results = detector.detect_and_score(new_rows, db_manager=db)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = _DEFAULT_CONTAMINATION,
        w_iso: float = _W_ISO,
        w_z: float = _W_Z,
        w_trend: float = _W_TREND,
        w_context: float = _W_CONTEXT,
        context_manager=None,
        score_threshold: float = _SCORE_THRESHOLD,
        cooldown_seconds: int = _COOLDOWN_SECONDS,
    ) -> None:
        if IsolationForest is None:
            raise ImportError("scikit-learn is required for AnomalyDetector")

        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=42,
        )
        self._is_fitted = False

        self.w_iso = w_iso
        self.w_z = w_z
        self.w_trend = w_trend
        self.w_context = w_context
        self.context_manager = context_manager

        self.score_threshold = score_threshold
        self._cooldown_seconds = cooldown_seconds
        self._root_cause = RootCauseAnalyzer()

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _rows_to_matrix(rows: List[Dict]) -> np.ndarray:
        """Convert metric dicts to an (N, 5) feature matrix."""
        X = []
        for r in rows:
            cpu = float(r.get("cpu_percent") or 0.0)
            ram = float(r.get("ram_percent") or 0.0)
            disk = float(r.get("disk_percent") or 0.0)
            gpu = r.get("gpu_percent")
            gpu_val = float(gpu) if gpu is not None else 0.0
            proc = int(r.get("process_count") or 0)
            X.append([cpu, ram, disk, gpu_val, proc])
        return np.asarray(X, dtype=float)

    def _apply_smoothing(self, rows: List[Dict], window: int = 3) -> List[Dict]:
        """Return a new list of rows where numeric metrics are smoothed by a
        simple moving average over `window` samples.

        This does not modify timestamps or textual fields; it only smooths
        numeric inputs used by the model so we reduce single-sample noise.
        """
        if not rows or window <= 1:
            return rows

        smoothed = []
        n = len(rows)
        keys = ("cpu_percent", "ram_percent", "disk_percent", "gpu_percent", "process_count")
        for i in range(n):
            start = max(0, i - (window - 1))
            window_rows = rows[start : i + 1]
            out = dict(rows[i])
            for k in keys:
                vals = []
                for r in window_rows:
                    v = r.get(k)
                    if v is None:
                        continue
                    try:
                        vals.append(float(v))
                    except Exception:
                        continue
                if not vals:
                    out[k] = None if k == "gpu_percent" else 0.0
                else:
                    out[k] = sum(vals) / len(vals)
            smoothed.append(out)
        return smoothed

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, data_rows: List[Dict]) -> None:
        """Train the IsolationForest on historical data and compute z-score
        baselines."""
        if not data_rows:
            raise ValueError("No data provided to train()")

        # Smooth training data to reduce transient noise
        smooth_rows = self._apply_smoothing(data_rows, window=3)
        X = self._rows_to_matrix(smooth_rows)
        self.model.fit(X)
        self._is_fitted = True

        # Also compute z-score baseline for root-cause
        self._root_cause.compute_baseline(data_rows)

    # ------------------------------------------------------------------
    # Detection (legacy, kept for backward compat)
    # ------------------------------------------------------------------

    def detect_anomalies(self, data_rows: List[Dict]) -> List[bool]:
        """Return list of booleans; True == anomaly (legacy API)."""
        if not self._is_fitted:
            raise RuntimeError("Model not trained.")
        if not data_rows:
            return []
        X = self._rows_to_matrix(data_rows)
        preds = self.model.predict(X)
        return [bool(p == -1) for p in preds]

    # ------------------------------------------------------------------
    # Composite scoring
    # ------------------------------------------------------------------

    def _normalise_iso_score(self, raw: float) -> float:
        """Map IsolationForest decision_function output to 0–1 (1=most anomalous).

        Boundary (raw ≈ 0) now maps to ~0.30 instead of 0.50, making
        borderline detections produce lower composite scores and reducing
        false positives."""
        # decision_function: positive → normal, negative → anomalous
        return round(max(0.0, min(1.0, 0.3 - raw)), 4)

    def score_row(
        self,
        row: Dict,
        trend_risk: float = 0.0,
        ignore_metrics: Optional[List[str]] = None,
    ) -> Dict:
        """Compute the composite anomaly score for a single row.

        Returns a dict with keys: ``anomaly_score``, ``severity``,
        ``iso_raw``, ``z_aggregate``, ``trend_risk``, ``context_score``,
        ``description``, ``root_cause``.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not trained.")

        X = self._rows_to_matrix([row])
        iso_raw = float(self.model.decision_function(X)[0])
        iso_norm = self._normalise_iso_score(iso_raw)

        # Z-score aggregate
        z_list = self._root_cause.analyze_event(row)
        # Optionally ignore some metrics (e.g. short-lived process_count spikes)
        if ignore_metrics:
            z_list = [(m, 0.0 if m in ignore_metrics else z, v, mean, std) for (m, z, v, mean, std) in z_list]

        # Apply lighter weights to bimodal / noisy metrics
        weighted_sum = 0.0
        for m, z, *_ in z_list:
            if m == "process_count":
                w = _PROC_WEIGHT
            elif m == "gpu_percent":
                w = _GPU_WEIGHT
            else:
                w = 1.0
            weighted_sum += abs(z) * w
        z_aggregate = weighted_sum
        # Normalise z_aggregate: map [0, 10] → [0, 1].
        # A z_aggregate of 10 corresponds to e.g. CPU z=+5, RAM z=+3, disk z=+2
        # — a genuinely severe multi-metric event.  The former divisor of 15
        # suppressed scores too aggressively.
        z_norm = min(1.0, z_aggregate / 10.0)

        trend_norm = max(0.0, min(1.0, trend_risk))

        # Context-aware signal
        ctx_norm = 0.0
        if self.context_manager is not None:
            try:
                ctx_raw = self.context_manager.predict(row)
                if ctx_raw is not None:
                    # decision_function: negative = more anomalous
                    ctx_norm = self._normalise_iso_score(ctx_raw)
            except Exception:
                pass

        anomaly_score = (
            self.w_iso * iso_norm
            + self.w_z * z_norm
            + self.w_trend * trend_norm
            + self.w_context * ctx_norm
        )
        anomaly_score = round(max(0.0, min(1.0, anomaly_score)), 4)

        # ── Critical-metric floor ──────────────────────────────────
        # The ML models (IsolationForest + context) sometimes under-score
        # genuine resource exhaustion, especially uni-variate spikes where
        # only 1 of 5 features is extreme.  Apply a deterministic floor
        # based on how many core metrics are critically elevated.
        #   2+ metrics ≥ 80%  →  at least High
        #   1  metric  ≥ 90%  →  at least High  (near-maxed resource)
        #   1  metric  ≥ 80%  →  at least Medium
        _core_vals = [
            float(row.get("cpu_percent") or 0),
            float(row.get("ram_percent") or 0),
            float(row.get("disk_percent") or 0),
        ]
        _n_crit = sum(1 for v in _core_vals if v >= 80)
        _peak = max(_core_vals)

        if _n_crit >= 2 or _peak >= 90:
            anomaly_score = round(max(anomaly_score, _SEV_HIGH), 4)
        elif _n_crit >= 1:
            anomaly_score = round(max(anomaly_score, _SEV_MEDIUM), 4)

        severity = self._score_to_severity(anomaly_score)

        # Generate description
        rc = self._root_cause.interpret(z_list)
        description = "; ".join(rc.get("lines", []))

        return {
            "anomaly_score": anomaly_score,
            "severity": severity,
            "iso_raw": round(iso_raw, 4),
            "z_aggregate": round(z_aggregate, 3),
            "trend_risk": round(trend_norm, 4),
            "context_score": round(ctx_norm, 4),
            "description": description,
            "root_cause": rc,
        }

    @staticmethod
    def _score_to_severity(score: float) -> str:
        if score >= _SEV_HIGH:
            return "High"
        if score >= _SEV_MEDIUM:
            return "Medium"
        return "Low"

    # ------------------------------------------------------------------
    # Batch detect + persist
    # ------------------------------------------------------------------

    def detect_and_score(
        self,
        rows: List[Dict],
        db_manager=None,
        trend_risk: float = 0.0,
    ) -> List[Dict]:
        """Detect anomalies, score them, and optionally persist to DB.

        Returns list of result dicts (one per detected anomaly).
        """
        # Apply light smoothing to incoming rows to reduce single-sample spikes
        smooth_rows = self._apply_smoothing(rows, window=3)
        flags = self.detect_anomalies(smooth_rows)
        results: List[Dict] = []

        for i, (orig_row, is_anomaly, smooth_row) in enumerate(zip(rows, flags, smooth_rows)):
            if not is_anomaly:
                continue
            # Decide if `process_count` contribution should be ignored due to lack
            # of temporal persistence (require sustained high z over 3 smoothed samples).
            ignore_metrics = []
            try:
                # compute z for current and previous two smoothed rows
                proc_threshold = 2.0
                sustained = True
                if i >= 2:
                    for j in (i - 2, i - 1, i):
                        zlist_j = self._root_cause.analyze_event(smooth_rows[j])
                        z_proc = next((z for m, z, *_ in zlist_j if m == "process_count"), 0.0)
                        if abs(z_proc) < proc_threshold:
                            sustained = False
                            break
                else:
                    sustained = False
                if not sustained:
                    ignore_metrics.append("process_count")
                else:
                    # Require a companion metric (e.g., cpu/ram/disk/gpu) to
                    # also be elevated; if process_count is the only elevated
                    # metric, ignore it to avoid noisy alerts from benign
                    # process churn.
                    try:
                        zlist_curr = self._root_cause.analyze_event(smooth_rows[i])
                        has_companion = any(
                            (m != "process_count" and abs(z) >= 1.0) for m, z, *_ in zlist_curr
                        )
                        if not has_companion:
                            ignore_metrics.append("process_count")
                    except Exception:
                        pass
            except Exception:
                # On any error, don't ignore (fail open)
                ignore_metrics = []

            # Score using the smoothed inputs but preserve original timestamp/metadata
            if ignore_metrics:
                info = self.score_row(smooth_row, trend_risk=trend_risk, ignore_metrics=ignore_metrics)
            else:
                info = self.score_row(smooth_row, trend_risk=trend_risk)
            info["timestamp"] = orig_row.get("timestamp", "")

            # ---- Composite score threshold gate ----
            # Only persist anomalies whose score exceeds the threshold.
            # This prevents the flood of low-confidence false positives.
            if info["anomaly_score"] < self.score_threshold:
                continue

            # ---- Cooldown gate ----
            # Suppress anomaly bursts by requiring a minimum gap between
            # persisted anomalies.
            if db_manager is not None and self._cooldown_seconds > 0:
                try:
                    recent = db_manager.get_recent_anomalies(limit=1)
                    if recent:
                        last_ts = datetime.fromisoformat(recent[0]["timestamp"])
                        try:
                            current_ts = datetime.fromisoformat(info["timestamp"])
                        except Exception:
                            current_ts = datetime.now()
                        if (current_ts - last_ts).total_seconds() < self._cooldown_seconds:
                            continue  # too soon since last anomaly
                except Exception:
                    pass  # on error, allow insertion

            if db_manager is not None:
                # Compute duration: how many consecutive flagged rows precede
                # this one (each row ≈ SAMPLING_INTERVAL_SECONDS apart).
                duration_s = 0.0
                try:
                    sampling = 5  # default
                    try:
                        from config import SAMPLING_INTERVAL_SECONDS
                        sampling = SAMPLING_INTERVAL_SECONDS
                    except ImportError:
                        pass
                    # Count consecutive anomalies backwards from this index
                    consec = 1
                    for k in range(i - 1, max(i - 20, -1), -1):
                        if k < 0 or k >= len(flags):
                            break
                        if flags[k]:
                            consec += 1
                        else:
                            break
                    duration_s = round(consec * sampling, 1)
                except Exception:
                    pass

                # Compute recurrence: how many anomalies of same severity
                # in the last 24 hours
                recurrence_count = 0
                try:
                    recurrence_count = db_manager.count_similar_anomalies(
                        info["severity"], hours=24
                    )
                except Exception:
                    pass

                # Serialize root-cause for storage
                rc_json = ""
                try:
                    rc_json = json.dumps(info.get("root_cause", {}), default=str)
                except Exception:
                    pass

                try:
                    anomaly_id = db_manager.insert_anomaly(
                        timestamp=info["timestamp"],
                        anomaly_score=info["anomaly_score"],
                        severity=info["severity"],
                        description=info["description"],
                        duration_s=duration_s,
                        recurrence_count=recurrence_count,
                        root_cause_json=rc_json,
                    )
                    info["anomaly_id"] = anomaly_id
                    info["duration_s"] = duration_s
                    info["recurrence_count"] = recurrence_count
                except Exception as exc:
                    logger.warning("Failed to persist anomaly: %s", exc)

            results.append(info)

        return results

    # Kept for backward compatibility
    def classify_severity(self, row: Dict) -> str:
        """Quick rule-based severity (legacy)."""
        cpu = float(row.get("cpu_percent") or 0.0)
        gpu_val = row.get("gpu_percent")
        gpu = float(gpu_val) if gpu_val is not None else 0.0
        if cpu > 90.0 or gpu > 90.0:
            return "High"
        if cpu > 75.0 or gpu > 75.0:
            return "Medium"
        return "Low"
