"""
Alerting Engine — send notifications through configurable channels.

Supports:
    * **Webhook** (HTTP POST JSON)
    * **System tray** (via Qt signal)
    * **Log** (always-on fallback)

All dispatched alerts are persisted to ``notification_log`` in the DB
via ``db_manager.insert_notification()``.

Usage::

    from analysis.alerting import AlertEngine

    engine = AlertEngine(db_manager=db_mgr)
    engine.configure(webhook_url="https://hooks.slack.com/...",
                     min_severity="High",
                     cooldown_seconds=300)
    engine.dispatch(anomaly_info)
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
from urllib import request as urllib_request
from urllib.error import URLError

logger = logging.getLogger("system_insight_engine")


_SEVERITY_RANK = {"Low": 1, "Medium": 2, "High": 3}


class AlertEngine:
    """Configurable multi-channel alert dispatcher.

    Thread-safe: configuration and dispatch can be called from different
    threads (e.g. the collector thread dispatches, the UI thread configures).
    """

    def __init__(self, db_manager=None) -> None:
        self._db = db_manager
        self._lock = threading.Lock()

        # Configuration (can be changed at runtime)
        self._webhook_url: str = ""
        self._min_severity: str = "High"  # Only alert on this level or above
        self._cooldown_seconds: int = 300
        self._enabled: bool = True

        # Internal state
        self._last_alert_time: float = 0.0
        self._qt_callback: Optional[Callable[[Dict], None]] = None

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def configure(
        self,
        webhook_url: str = "",
        min_severity: str = "High",
        cooldown_seconds: int = 300,
        enabled: bool = True,
    ) -> None:
        """Update alerting configuration at runtime."""
        with self._lock:
            self._webhook_url = webhook_url.strip()
            self._min_severity = min_severity
            self._cooldown_seconds = max(0, cooldown_seconds)
            self._enabled = enabled

    def set_qt_callback(self, callback: Callable[[Dict], None]) -> None:
        """Register a Qt-side callback for tray/toast notifications."""
        with self._lock:
            self._qt_callback = callback

    @property
    def is_configured(self) -> bool:
        return bool(self._webhook_url)

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def dispatch(self, anomaly_info: Dict) -> bool:
        """Evaluate and dispatch an alert for the given anomaly.

        Returns True if an alert was actually sent (passes severity +
        cooldown gates), False otherwise.
        """
        with self._lock:
            if not self._enabled:
                return False

            severity = anomaly_info.get("severity", "Low")
            if _SEVERITY_RANK.get(severity, 0) < _SEVERITY_RANK.get(self._min_severity, 3):
                return False

            now = time.monotonic()
            if now - self._last_alert_time < self._cooldown_seconds:
                return False

            self._last_alert_time = now

        # Build payload
        payload = self._build_payload(anomaly_info)

        # Always log
        logger.info("ALERT [%s]: %s", severity, payload.get("text", ""))

        # Persist to DB
        self._persist(severity, payload, anomaly_info)

        # Webhook (async to avoid blocking the collector thread)
        if self._webhook_url:
            t = threading.Thread(
                target=self._send_webhook,
                args=(self._webhook_url, payload),
                daemon=True,
            )
            t.start()

        # Qt callback (tray notification)
        cb = self._qt_callback
        if cb is not None:
            try:
                cb(payload)
            except Exception as exc:
                logger.debug("Qt alert callback failed: %s", exc)

        return True

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _build_payload(info: Dict) -> Dict[str, Any]:
        """Build a JSON-serialisable alert payload."""
        ts = info.get("timestamp", datetime.now(timezone.utc).isoformat())
        severity = info.get("severity", "Unknown")
        score = info.get("anomaly_score", 0)
        desc = info.get("description", "")
        duration = info.get("duration_s", 0)
        recurrence = info.get("recurrence_count", 0)

        text = f"[{severity}] {desc}"
        if duration:
            text += f" (sustained {duration:.0f}s)"
        if recurrence:
            text += f" — {recurrence} similar in 24h"

        return {
            "text": text,
            "severity": severity,
            "score": round(score, 3) if score else 0,
            "timestamp": ts,
            "duration_s": duration,
            "recurrence_count": recurrence,
            "description": desc,
        }

    def _persist(self, severity: str, payload: Dict, info: Dict) -> None:
        """Save alert to notification_log."""
        if self._db is None:
            return
        try:
            channel = "webhook" if self._webhook_url else "log"
            self._db.insert_notification(
                level=severity,
                channel=channel,
                message=payload.get("text", ""),
                anomaly_id=info.get("anomaly_id"),
            )
        except Exception as exc:
            logger.debug("Failed to persist notification: %s", exc)

    @staticmethod
    def _send_webhook(url: str, payload: Dict) -> None:
        """POST JSON payload to webhook URL (blocking, run in thread)."""
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib_request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib_request.urlopen(req, timeout=10) as resp:
                logger.debug("Webhook response: %s", resp.status)
        except URLError as exc:
            logger.warning("Webhook delivery failed: %s", exc)
        except Exception as exc:
            logger.warning("Webhook error: %s", exc)


__all__ = ["AlertEngine"]
