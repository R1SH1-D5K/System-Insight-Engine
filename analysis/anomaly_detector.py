"""
Anomaly Detector — IsolationForest with composite scoring.

How a sample becomes an anomaly:

1. *Candidate*: the IsolationForest finds it unusual **and** at least one metric
   is clearly above its normal level, or CPU/RAM stays critically high.
2. *Score*: IsolationForest + z-scores + trend + time-of-day model, 0-1.
3. *Event*: neighbouring candidates are merged and reported once, at the peak.

Two deliberate choices keep this quiet when nothing is wrong:

* Only *increases* count.  An idle PC is not a problem.
* Disk usage is a slowly changing level, not behaviour.  It has its own simple
  rule (:meth:`AnomalyDetector.check_disk`) and never feeds the model.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
from sklearn.ensemble import IsolationForest

import config
from analysis.root_cause import RootCauseAnalyzer

logger = logging.getLogger("system_insight_engine")

FEATURES = ("cpu_percent", "ram_percent", "gpu_percent", "process_count")

# Influence of each metric on the z-score part.  Process count is noisy, and the
# GPU is either idle or busy, so ordinary use looks extreme next to its mean.
_Z_WEIGHTS = {"cpu_percent": 1.0, "ram_percent": 1.0,
              "gpu_percent": 0.4, "process_count": 0.2}

MIN_Z = 2.0                  # "clearly above normal"
CPU_CRITICAL = 95.0
RAM_CRITICAL = 92.0
SUSTAINED_SAMPLES = 12       # one minute at the default interval
_SMOOTH = 3
_SEVERITY_RANK = {"Low": 1, "Medium": 2, "High": 3}


class AnomalyDetector:
    """Usage::

        detector = AnomalyDetector()
        detector.train(historical_rows)
        results = detector.detect_and_score(new_rows, db_manager=db)
    """

    def __init__(self, n_estimators: int = 100, context_manager=None) -> None:
        self._n_estimators = n_estimators
        self.model: Optional[IsolationForest] = None
        self.context_manager = context_manager
        self._root_cause = RootCauseAnalyzer()

    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    # ------------------------------------------------------------------
    # Features and training
    # ------------------------------------------------------------------

    @staticmethod
    def _rows_to_matrix(rows: List[Dict]) -> np.ndarray:
        return np.array(
            [[float(r.get(k) or 0.0) for k in FEATURES] for r in rows], dtype=float,
        ).reshape(-1, len(FEATURES))

    @staticmethod
    def smooth(rows: List[Dict], window: int = _SMOOTH) -> List[Dict]:
        """Trailing moving average, so a single spiky sample can't trigger."""
        out = []
        for i, row in enumerate(rows):
            chunk = rows[max(0, i - window + 1): i + 1]
            smoothed = dict(row)
            for key in FEATURES:
                vals = [float(r[key]) for r in chunk if r.get(key) is not None]
                smoothed[key] = sum(vals) / len(vals) if vals else None
            out.append(smoothed)
        return out

    def train(self, data_rows: List[Dict]) -> None:
        """Learn what is normal from historical rows."""
        if not data_rows:
            raise ValueError("No data provided to train()")
        rows = self.smooth(data_rows)
        model = IsolationForest(
            n_estimators=self._n_estimators,
            contamination=min(0.5, max(0.001, config.ANOMALY_CONTAMINATION)),
            random_state=42,
        )
        model.fit(self._rows_to_matrix(rows))
        self._root_cause.compute_baseline(rows)
        self.model = model

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_iso_score(raw: float) -> float:
        """Map decision_function output to 0-1 (1 = most anomalous); the
        model's own decision boundary (raw = 0) lands at 0.3."""
        return max(0.0, min(1.0, 0.3 - raw))

    @staticmethod
    def _score_to_severity(score: float) -> str:
        if score >= config.SEVERITY_HIGH:
            return "High"
        if score >= config.SEVERITY_MEDIUM:
            return "Medium"
        return "Low"

    def _z_scores(self, row: Dict) -> List[tuple]:
        return [z for z in self._root_cause.analyze_event(row) if z[0] in FEATURES]

    def score_row(self, row: Dict, trend_risk: float = 0.0) -> Dict:
        """Compute the composite anomaly score (0-1) for one row."""
        if self.model is None:
            raise RuntimeError("Model not trained.")

        iso_raw = float(self.model.decision_function(self._rows_to_matrix([row]))[0])
        z_list = self._z_scores(row)
        z_aggregate = sum(max(0.0, z) * _Z_WEIGHTS[m] for m, z, *_ in z_list)
        trend = max(0.0, min(1.0, trend_risk))

        iso = self._normalise_iso_score(iso_raw)
        context = iso  # no model for this time of day yet: reuse the general one
        if self.context_manager is not None:
            context_raw = self.context_manager.predict(row)
            if context_raw is not None:
                context = self._normalise_iso_score(context_raw)

        score = (config.ANOMALY_WEIGHT_ISO * iso
                 + config.ANOMALY_WEIGHT_Z * min(1.0, z_aggregate / 10.0)
                 + config.ANOMALY_WEIGHT_TREND * trend
                 + config.ANOMALY_WEIGHT_CONTEXT * context)

        elevated = [m for m, z, *_ in z_list if z >= MIN_Z and m != "process_count"]
        if config.ENABLE_MULTI_METRIC_CORRELATION and len(elevated) >= 2:
            score += 0.05 * (len(elevated) - 1)

        # Real resource exhaustion must never be under-reported by the model.
        cpu = float(row.get("cpu_percent") or 0)
        ram = float(row.get("ram_percent") or 0)
        if cpu >= CPU_CRITICAL or ram >= RAM_CRITICAL or min(cpu, ram) >= 80:
            score = max(score, config.SEVERITY_HIGH)
        elif max(cpu, ram) >= 85:
            score = max(score, config.SEVERITY_MEDIUM)

        score = round(max(0.0, min(1.0, score)), 4)
        root_cause = self._root_cause.interpret(z_list)
        return {
            "anomaly_score": score,
            "severity": self._score_to_severity(score),
            "iso_raw": round(iso_raw, 4),
            "z_aggregate": round(z_aggregate, 3),
            "trend_risk": round(trend, 4),
            "context_score": round(context, 4),
            "description": root_cause["summary"],
            "root_cause": root_cause,
        }

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def _find_candidates(self, rows: List[Dict]) -> List[bool]:
        """Flag each (smoothed) row that deserves scoring."""
        outlier = self.model.predict(self._rows_to_matrix(rows)) == -1
        flags = [
            bool(outlier[i]) and any(
                z >= MIN_Z for m, z, *_ in self._z_scores(row) if m != "process_count")
            for i, row in enumerate(rows)
        ]
        # A pinned resource counts from the start of the pinned stretch, once
        # that stretch is long enough, whatever the model thinks of it.
        for metric, limit in (("cpu_percent", CPU_CRITICAL), ("ram_percent", RAM_CRITICAL)):
            run = 0
            for i, row in enumerate(rows):
                run = run + 1 if (row.get(metric) or 0) >= limit else 0
                if run >= SUSTAINED_SAMPLES:
                    flags[i - run + 1: i + 1] = [True] * run
        return flags

    def detect_and_score(
        self,
        rows: List[Dict],
        db_manager=None,
        trend_risk: float = 0.0,
        skip: int = 0,
    ) -> List[Dict]:
        """Detect anomalies in *rows* (oldest first), one result per event.

        Args:
            skip: number of leading rows that were already analysed and are
                passed only as context for smoothing and duration.
            db_manager: if given, events are stored and the cooldown applies.
        """
        if self.model is None:
            raise RuntimeError("Model not trained.")
        if len(rows) <= skip:
            return []

        smoothed = self.smooth(rows)
        flags = self._find_candidates(smoothed)

        results: List[Dict] = []
        i = 0
        while i < len(rows):
            if not flags[i]:
                i += 1
                continue
            start = i
            while i < len(rows) and flags[i]:
                i += 1
            if i <= skip:
                continue
            scored = [(self.score_row(smoothed[k], trend_risk), k)
                      for k in range(max(start, skip), i)]
            info, peak = max(scored, key=lambda item: item[0]["anomaly_score"])
            if info["anomaly_score"] < config.ANOMALY_SCORE_THRESHOLD:
                continue
            info["timestamp"] = rows[peak]["timestamp"]
            info["duration_s"] = self._duration(rows[start], rows[i - 1])
            if db_manager is not None and not self._store(info, db_manager):
                continue
            results.append(info)
        return results

    @staticmethod
    def _duration(first: Dict, last: Dict) -> float:
        span = (datetime.fromisoformat(last["timestamp"])
                - datetime.fromisoformat(first["timestamp"])).total_seconds()
        return round(max(0.0, span) + config.SAMPLING_INTERVAL_SECONDS, 1)

    def _store(self, info: Dict, db_manager) -> bool:
        """Persist *info* unless the cooldown suppresses it.  A more severe
        event always gets through."""
        when = datetime.fromisoformat(info["timestamp"])
        window = (when - timedelta(seconds=config.ANOMALY_COOLDOWN_SECONDS)).isoformat()
        nearby = [a for a in db_manager.get_anomalies_in_range(window, info["timestamp"])
                  if not _is_disk_rule(a)]
        rank = _SEVERITY_RANK[info["severity"]]
        if any(_SEVERITY_RANK.get(a["severity"], 0) >= rank for a in nearby):
            return False
        _insert(info, db_manager)
        return True

    # ------------------------------------------------------------------
    # Disk rule
    # ------------------------------------------------------------------

    @staticmethod
    def check_disk(row: Dict, db_manager) -> Optional[Dict]:
        """Report a nearly full system drive, at most once every 24 hours."""
        disk = row.get("disk_percent")
        if disk is None or disk < config.UI_THRESHOLD_CRITICAL:
            return None
        when = datetime.fromisoformat(row["timestamp"])
        since = (when - timedelta(hours=24)).isoformat()
        if any(_is_disk_rule(a)
               for a in db_manager.get_anomalies_in_range(since, row["timestamp"])):
            return None
        summary = f"System drive is {disk:.0f}% full"
        score = config.SEVERITY_HIGH if disk >= config.DISK_THRESHOLD_PERCENT \
            else config.SEVERITY_MEDIUM
        info = {
            "timestamp": row["timestamp"],
            "anomaly_score": score,
            "severity": AnomalyDetector._score_to_severity(score),
            "description": summary,
            "duration_s": 0.0,
            "root_cause": {
                "rule": "disk_full",
                "summary": summary,
                "lines": [summary],
                "actions": ["Free disk space: empty the recycle bin, clear temporary "
                            "files, or move large files to another drive."],
                "contributors": [],
            },
        }
        _insert(info, db_manager)
        return info


def _is_disk_rule(anomaly: Dict) -> bool:
    return '"rule": "disk_full"' in (anomaly.get("root_cause_json") or "")


def _insert(info: Dict, db_manager) -> None:
    info["recurrence_count"] = db_manager.count_similar_anomalies(
        info["severity"], hours=24)
    info["anomaly_id"] = db_manager.insert_anomaly(
        timestamp=info["timestamp"],
        anomaly_score=info["anomaly_score"],
        severity=info["severity"],
        description=info["description"],
        duration_s=info["duration_s"],
        recurrence_count=info["recurrence_count"],
        root_cause_json=json.dumps(info["root_cause"]),
    )


__all__ = ["AnomalyDetector", "FEATURES"]
