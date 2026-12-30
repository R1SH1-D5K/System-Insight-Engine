"""
Alerting Engine — send notifications through configurable channels.

Supports:
    * **Webhook** (HTTP POST JSON)
    * **Desktop** (callback registered by the UI)
    * **Log** (always-on fallback)

All dispatched alerts are persisted to ``notification_log`` in the DB
via ``db_manager.insert_notification()``.

Usage::

    from analysis.alerting import AlertEngine

    engine = AlertEngine(db_manager=db_mgr)
    engine.dispatch(anomaly_info)   # options come from config.ALERT_*
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Tuple
from urllib import request as urllib_request
from urllib.error import URLError

import config

logger = logging.getLogger("system_insight_engine")


_SEVERITY_RANK = {"Low": 1, "Medium": 2, "High": 3}


class AlertEngine:
    """Sends anomalies to the log, the desktop and an optional webhook.

    All options are read from ``config`` on every dispatch, so changes made in
    the Settings dialog apply immediately.
    """

    def __init__(self, db_manager=None) -> None:
        self._db = db_manager
        self._lock = threading.Lock()
        self._last_alert: Optional[Tuple[float, int]] = None  # (time, rank)
        self._desktop_callback: Optional[Callable[[Dict], None]] = None

    def set_desktop_callback(self, callback: Callable[[Dict], None]) -> None:
        """Register a function showing a desktop notification.  It is called
        from the analysis thread."""
        self._desktop_callback = callback

    def dispatch(self, anomaly_info: Dict) -> bool:
        """Send an alert if severity and cooldown allow it.

        An alert more severe than the previous one ignores the cooldown.
        """
        severity = anomaly_info.get("severity", "Low")
        rank = _SEVERITY_RANK.get(severity, 0)
        if rank < _SEVERITY_RANK.get(config.ALERT_MIN_SEVERITY, 3):
            return False

        with self._lock:
            now = time.monotonic()
            if self._last_alert is not None:
                sent_at, sent_rank = self._last_alert
                if (now - sent_at < config.ALERT_COOLDOWN_SECONDS
                        and rank <= sent_rank):
                    return False
            self._last_alert = (now, rank)

        payload = self._build_payload(anomaly_info)
        logger.info("ALERT [%s]: %s", severity, payload["text"])

        url = config.ALERT_WEBHOOK_URL.strip()
        if url and not url.lower().startswith(("https://", "http://")):
            logger.warning("Webhook URL ignored: it must start with http(s)://")
            url = ""
        self._persist(severity, payload, anomaly_info, "webhook" if url else "log")
        if url:
            threading.Thread(
                target=self._send_webhook, args=(url, payload), daemon=True,
            ).start()

        if self._desktop_callback is not None and config.ENABLE_ANOMALY_NOTIFICATIONS:
            self._desktop_callback(payload)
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
            "text": text,       # Slack, Mattermost, Teams
            "content": text,    # Discord
            "severity": severity,
            "score": round(score, 3) if score else 0,
            "timestamp": ts,
            "duration_s": duration,
            "recurrence_count": recurrence,
            "description": desc,
        }

    def _persist(self, severity: str, payload: Dict, info: Dict, channel: str) -> None:
        """Save alert to notification_log."""
        if self._db is None:
            return
        try:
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
                headers={"Content-Type": "application/json",
                         "User-Agent": "SystemInsightEngine/2.0"},
                method="POST",
            )
            with urllib_request.urlopen(req, timeout=10) as resp:
                logger.debug("Webhook response: %s", resp.status)
        except URLError as exc:
            logger.warning("Webhook delivery failed: %s", exc)
        except Exception as exc:
            logger.warning("Webhook error: %s", exc)


__all__ = ["AlertEngine"]
