"""Entry point for System Insight Engine."""

import sys
import threading
import time
import logging
from datetime import datetime, timedelta

from PySide6.QtWidgets import QApplication

from config import setup_logging, SAMPLING_INTERVAL_SECONDS, RETENTION_DAYS
from database.db_manager import DatabaseManager
from monitor.collector import SystemMonitor
from ui.main_window import MainWindow

logger = setup_logging()


def _load_persisted_settings(db_manager: DatabaseManager) -> None:
    """Restore settings from the app_settings table into config module."""
    import config as cfg
    try:
        saved = db_manager.get_all_settings()
    except Exception:
        return

    if not saved:
        return

    # Mapping of setting key → (config attr name, converter)
    _MAP = {
        "SAMPLING_INTERVAL_SECONDS": ("SAMPLING_INTERVAL_SECONDS", int),
        "RETENTION_DAYS": ("RETENTION_DAYS", int),
        "ANOMALY_COOLDOWN_SECONDS": ("ANOMALY_COOLDOWN_SECONDS", int),
        "ANOMALY_SCORE_THRESHOLD": ("ANOMALY_SCORE_THRESHOLD", float),
        "SEVERITY_HIGH": ("SEVERITY_HIGH", float),
        "SEVERITY_MEDIUM": ("SEVERITY_MEDIUM", float),
        "ANOMALY_CONTAMINATION": ("ANOMALY_CONTAMINATION", float),
        "DISK_THRESHOLD_PERCENT": ("DISK_THRESHOLD_PERCENT", float),
        "PROCESS_TOP_N": ("PROCESS_TOP_N", int),
        "PROCESS_SIGMA_THRESHOLD": ("PROCESS_SIGMA_THRESHOLD", float),
        "ALERT_WEBHOOK_URL": ("ALERT_WEBHOOK_URL", str),
        "ALERT_MIN_SEVERITY": ("ALERT_MIN_SEVERITY", str),
        "ALERT_COOLDOWN_SECONDS": ("ALERT_COOLDOWN_SECONDS", int),
        "ENABLE_GPU_MONITORING": ("ENABLE_GPU_MONITORING", lambda v: v.lower() in ("true", "1")),
        "ENABLE_ANOMALY_NOTIFICATIONS": ("ENABLE_ANOMALY_NOTIFICATIONS", lambda v: v.lower() in ("true", "1")),
        "ENABLE_MULTI_METRIC_CORRELATION": ("ENABLE_MULTI_METRIC_CORRELATION", lambda v: v.lower() in ("true", "1")),
        "ENABLE_ROLLING_BASELINE": ("ENABLE_ROLLING_BASELINE", lambda v: v.lower() in ("true", "1")),
        "UI_DEFAULT_THEME": ("UI_DEFAULT_THEME", str),
        "UI_SHOW_ANOMALY_MARKERS": ("UI_SHOW_ANOMALY_MARKERS", lambda v: v.lower() in ("true", "1")),
        "UI_SHOW_THRESHOLD_LINES": ("UI_SHOW_THRESHOLD_LINES", lambda v: v.lower() in ("true", "1")),
        "UI_ROLLING_AVG_DEFAULT": ("UI_ROLLING_AVG_DEFAULT", lambda v: v.lower() in ("true", "1")),
    }

    applied = 0
    for key, val_str in saved.items():
        if key not in _MAP:
            continue
        attr, conv = _MAP[key]
        try:
            setattr(cfg, attr, conv(val_str))
            applied += 1
        except (ValueError, TypeError):
            pass

    if applied:
        logger.info("Restored %d persisted settings from database.", applied)


def _background_analysis(db_manager: DatabaseManager) -> None:
    """Run periodic anomaly detection, context model retraining, and data
    pruning in a background daemon thread.

    Cycle:
      - Every 60 s: batch anomaly detection on new rows.
      - Every 6 h:  retrain context models & prune old data.
    """
    from analysis.anomaly_detector import AnomalyDetector
    from analysis.context_model import ContextManager
    from analysis.predictive import compute_live_trend_risk
    from analysis.alerting import AlertEngine
    from config import (
        ALERT_WEBHOOK_URL, ALERT_MIN_SEVERITY, ALERT_COOLDOWN_SECONDS,
    )

    context_mgr = None
    try:
        context_mgr = ContextManager()
    except ImportError:
        logger.warning("ContextManager unavailable (sklearn missing).")

    detector = AnomalyDetector(context_manager=context_mgr)

    # Alerting engine
    alert_engine = AlertEngine(db_manager=db_manager)
    alert_engine.configure(
        webhook_url=ALERT_WEBHOOK_URL,
        min_severity=ALERT_MIN_SEVERITY,
        cooldown_seconds=ALERT_COOLDOWN_SECONDS,
    )
    # Prime cpu_percent (first non-blocking call returns 0)
    import psutil as _ps
    _ps.cpu_percent(interval=None)

    last_train_time = 0.0
    TRAIN_INTERVAL = 6 * 3600  # 6 hours

    while True:
        try:
            time.sleep(60)

            rows = db_manager.get_recent_metrics(limit=500)
            if len(rows) < 50:
                continue

            # (Re-)train if needed
            now = time.time()
            if now - last_train_time > TRAIN_INTERVAL:
                all_rows = db_manager.get_all_metrics()
                try:
                    detector.train(all_rows)
                    logger.info("Anomaly detector retrained on %d rows.", len(all_rows))
                except Exception as exc:
                    logger.warning("Detector training failed: %s", exc)

                if context_mgr is not None:
                    try:
                        context_mgr.retrain_models(all_rows)
                    except Exception as exc:
                        logger.warning("Context model retrain failed: %s", exc)

                # Prune old data
                try:
                    deleted = db_manager.prune_old_data(days=RETENTION_DAYS)
                    if deleted:
                        logger.info("Pruned %d old metric rows.", deleted)
                except Exception:
                    pass

                last_train_time = now

            if not detector._is_fitted:
                continue

            # Run anomaly detection on fresh rows (last 60 samples ≈ 5 min)
            fresh = db_manager.get_recent_metrics(limit=60)
            # Get existing anomaly timestamps to avoid duplicates
            try:
                existing = {
                    a["timestamp"]
                    for a in db_manager.get_recent_anomalies(limit=5000)
                }
            except Exception:
                existing = set()

            new_rows = [r for r in fresh if r.get("timestamp") not in existing]
            if not new_rows:
                continue

            # Trend risk — use live metric trajectory (CPU/RAM slope +
            # disk proximity) instead of a simple anomaly count.
            trend = compute_live_trend_risk(rows)

            results = detector.detect_and_score(
                new_rows, db_manager=db_manager, trend_risk=trend,
            )
            if results:
                logger.info(
                    "Detected %d new anomalies in background cycle.", len(results)
                )
                # Dispatch alerts for significant anomalies
                for anomaly in results:
                    try:
                        alert_engine.dispatch(anomaly)
                    except Exception:
                        pass

        except Exception as exc:
            logger.debug("Background analysis error: %s", exc)


def main():
    db_manager = DatabaseManager("system_metrics.db")

    # ── Load persisted settings ────────────────────────────────────────
    _load_persisted_settings(db_manager)

    monitor = SystemMonitor()

    # Background monitoring thread
    monitor_thread = threading.Thread(
        target=monitor.start_monitoring,
        args=(SAMPLING_INTERVAL_SECONDS, db_manager),
        daemon=True,
    )
    monitor_thread.start()

    # Background analysis thread
    analysis_thread = threading.Thread(
        target=_background_analysis,
        args=(db_manager,),
        daemon=True,
    )
    analysis_thread.start()

    # Qt application
    app = QApplication(sys.argv)
    window = MainWindow(database_manager=db_manager)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
