"""
Engine — owns the background work and is the UI's only link to it.

Two daemon threads run while the app is open:

* **collector**: takes a sample every ``SAMPLING_INTERVAL_SECONDS``, stores it
  and publishes a snapshot (metrics, processes, health) for the UI.
* **analysis**: every minute checks the new samples for anomalies; every six
  hours relearns what is normal and prunes old data.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional

import config
from analysis.alerting import AlertEngine
from analysis.health_score import HealthScorer
from analysis.predictive import compute_live_trend_risk
from analysis.process_baseline import get_process_anomalies, update_baselines
from monitor.collector import SystemMonitor

logger = logging.getLogger("system_insight_engine")

ANALYSIS_INTERVAL = 60
TRAIN_INTERVAL = 6 * 3600
MIN_TRAINING_ROWS = 120
MIN_ROLLING_ROWS = 1000      # with fewer recent samples, learn from all history
CONTEXT_ROWS = 24            # earlier samples re-read for smoothing and duration
BASELINE_EVERY_SECONDS = 30


class Engine:
    """Starts, stops and exposes the monitoring and analysis threads."""

    def __init__(self, db_manager, monitor: Optional[SystemMonitor] = None) -> None:
        self.db = db_manager
        self.alerts = AlertEngine(db_manager)
        self._monitor = monitor or SystemMonitor()
        self._health = HealthScorer()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._snapshot: Dict = {}
        self._last_success = 0.0
        self._last_baseline = 0.0
        self._threads: List[threading.Thread] = []

        self._detector = None
        self._contexts = None
        self._last_train: Optional[float] = None
        self._last_id = 0

    # ------------------------------------------------------------------
    # Public API (safe to call from the UI thread)
    # ------------------------------------------------------------------

    def start(self) -> None:
        for name, target in (("collector", self._collect_loop),
                             ("analysis", self._analysis_loop)):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        """Ask both threads to finish and wait briefly for them."""
        self._stop.set()
        self._wake.set()
        for thread in self._threads:
            thread.join(timeout=5)

    def settings_changed(self) -> None:
        """Apply a new sampling interval without waiting out the old one."""
        self._wake.set()

    def snapshot(self) -> Dict:
        """Latest sample plus ``health`` and ``process_anomalies``; {} at start."""
        with self._lock:
            return dict(self._snapshot)

    @property
    def is_collecting(self) -> bool:
        """False when samples have stopped arriving."""
        allowed = max(20.0, config.SAMPLING_INTERVAL_SECONDS * 3)
        return time.monotonic() - self._last_success < allowed

    @property
    def is_learning(self) -> bool:
        """True until there is enough history to detect anomalies."""
        return self._detector is None or not self._detector.is_fitted

    # ------------------------------------------------------------------
    # Collection
    # ------------------------------------------------------------------

    def _collect_loop(self) -> None:
        logger.info("Monitoring started (interval: %ds)",
                    config.SAMPLING_INTERVAL_SECONDS)
        # The first CPU reading needs a moment to measure over.
        self._stop.wait(1.0)
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.collect_once()
                self._last_success = time.monotonic()
            except Exception:
                # One bad sample must not end monitoring.
                logger.exception("Could not collect a sample")
            elapsed = time.monotonic() - started
            self._wake.wait(max(0.5, config.SAMPLING_INTERVAL_SECONDS - elapsed))
            self._wake.clear()

    def collect_once(self) -> Dict:
        """Take, store and publish one sample."""
        sample = self._monitor.collect_metrics()
        self.db.insert_metrics(**{key: sample[key] for key in (
            "timestamp", "cpu_percent", "ram_percent", "disk_percent",
            "process_count", "top_process_name", "top_process_memory_mb",
            "gpu_percent", "gpu_memory_mb", "gpu_name")})

        processes = sample["processes"]
        now = time.monotonic()
        if not self._last_baseline or now - self._last_baseline >= BASELINE_EVERY_SECONDS:
            update_baselines(self.db, processes, config.PROCESS_TOP_N)
            self._last_baseline = now
        unusual = get_process_anomalies(
            self.db, processes, config.PROCESS_SIGMA_THRESHOLD, config.PROCESS_TOP_N)

        hour_ago = (datetime.now() - timedelta(hours=1)).isoformat()
        recent = [a for a in self.db.get_anomalies_in_range(hour_ago, sample["timestamp"])
                  if a["status"] == "active"]
        sample["process_anomalies"] = unusual
        sample["health"] = self._health.compute(
            cpu_pct=sample["cpu_percent"], ram_pct=sample["ram_percent"],
            disk_pct=sample["disk_percent"], gpu_pct=sample["gpu_percent"],
            anomaly_count_hour=len(recent), process_anomaly_count=len(unusual))
        with self._lock:
            self._snapshot = sample
        return sample

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def _analysis_loop(self) -> None:
        # Imported here: scikit-learn takes seconds to load and would delay
        # the window from appearing.
        from analysis.anomaly_detector import AnomalyDetector
        from analysis.context_model import ContextManager
        self._contexts = ContextManager()
        self._detector = AnomalyDetector(context_manager=self._contexts)
        latest = self.db.get_latest_metrics()
        self._last_id = latest["id"] if latest else 0

        delay = 5.0
        while not self._stop.wait(delay):
            delay = ANALYSIS_INTERVAL
            try:
                self.analyse_once()
            except Exception:
                logger.exception("Analysis cycle failed")

    def analyse_once(self) -> List[Dict]:
        """Train if due, then check samples that arrived since the last call."""
        now = time.monotonic()
        if self._last_train is None or now - self._last_train > TRAIN_INTERVAL:
            if self._train():
                self._last_train = now
            self._prune()

        fresh = self.db.get_metrics_after_id(self._last_id)
        if not fresh:
            return []
        self._last_id = fresh[-1]["id"]

        found: List[Dict] = []
        disk = self._detector.check_disk(fresh[-1], self.db)
        if disk:
            found.append(disk)
        if self._detector.is_fitted:
            # Context must be continuous: skip samples from an earlier session.
            oldest = (datetime.fromisoformat(fresh[0]["timestamp"])
                      - timedelta(seconds=CONTEXT_ROWS * config.SAMPLING_INTERVAL_SECONDS * 2)
                      ).isoformat()
            context = [r for r in self.db.get_recent_metrics(len(fresh) + CONTEXT_ROWS)
                       if r["id"] < fresh[0]["id"] and r["timestamp"] >= oldest]
            rows = context + fresh
            found += self._detector.detect_and_score(
                rows, db_manager=self.db, skip=len(context),
                trend_risk=compute_live_trend_risk(rows))
        for anomaly in found:
            logger.info("Anomaly [%s]: %s", anomaly["severity"], anomaly["description"])
            self.alerts.dispatch(anomaly)
        return found

    def _train(self) -> bool:
        rows = self.db.get_all_metrics()
        if config.ENABLE_ROLLING_BASELINE and rows:
            cutoff = (datetime.fromisoformat(rows[-1]["timestamp"])
                      - timedelta(days=config.ROLLING_BASELINE_DAYS)).isoformat()
            recent = [r for r in rows if r["timestamp"] >= cutoff]
            if len(recent) >= MIN_ROLLING_ROWS:
                rows = recent
        if len(rows) < MIN_TRAINING_ROWS:
            return False
        self._detector.train(rows)
        self._contexts.retrain_models(rows)
        logger.info("Learned normal behaviour from %d samples.", len(rows))
        return True

    def _prune(self) -> None:
        deleted = self.db.prune_old_data(days=config.RETENTION_DAYS)
        if deleted:
            logger.info("Pruned %d samples older than %d days.",
                        deleted, config.RETENTION_DAYS)


__all__ = ["Engine"]
