"""Insights tab: what each anomaly was, why it happened, and what is ahead."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget,
)

import config
from analysis.incident_correlator import correlate_incidents
from analysis.predictive import detect_memory_leak, estimate_time_to_threshold
from analysis.root_cause import RootCauseAnalyzer, describe_anomaly
from ui.theme import colors, severity_color
from ui.widgets import (
    AnomalyDelegate, ContributionBars, card, format_duration, label,
)

logger = logging.getLogger("system_insight_engine")

_TREND_BEFORE = timedelta(minutes=20)
_TREND_AFTER = timedelta(minutes=5)


class InsightsTab(QWidget):
    status_changed = Signal()

    def __init__(self, engine) -> None:
        super().__init__()
        self._engine = engine
        self._db = engine.db
        self._selected: Optional[Dict] = None
        self._shown_ids: Optional[tuple] = None
        self._last_outlook = 0.0

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 10)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_list())
        splitter.addWidget(self._build_details())
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([440, 760])
        root.addWidget(splitter)
        self._show_details(None)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_list(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(330)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 6, 0)
        filters = QHBoxLayout()
        self._status_filter = QComboBox()
        self._status_filter.addItems(["Active", "All"])
        self._status_filter.setToolTip(
            "All also shows acknowledged, snoozed and dismissed anomalies")
        self._severity_filter = QComboBox()
        self._severity_filter.addItems(["Any severity", "High", "Medium", "Low"])
        for box in (self._status_filter, self._severity_filter):
            box.currentIndexChanged.connect(lambda _: self.refresh())
            filters.addWidget(box)
        filters.addStretch()
        self._count = label("", "subtitle")
        filters.addWidget(self._count)
        layout.addLayout(filters)

        self._incidents = label("", "incident-banner", wrap=True)
        layout.addWidget(self._incidents)

        self._list = QListWidget()
        self._list.setMouseTracking(True)
        self._list.setItemDelegate(AnomalyDelegate(self._list))
        self._list.currentItemChanged.connect(
            lambda item, _old: self._show_details(item.data(Qt.UserRole) if item else None))
        layout.addWidget(self._list, 1)
        self._empty = label("", "status-reason", wrap=True)
        self._empty.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._empty, 1)
        return panel

    def _build_details(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget()
        page.setProperty("class", "page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 0, 8, 0)
        layout.setSpacing(12)

        self._overview, overview = card()
        head = QHBoxLayout()
        self._title = QLabel()
        self._title.setTextFormat(Qt.PlainText)
        head.addWidget(self._title)
        head.addStretch()
        self._score = label("", "status-reason")
        head.addWidget(self._score)
        overview.addLayout(head)
        self._what = label("", wrap=True)
        self._when = label("", "subtitle", wrap=True)
        overview.addWidget(self._what)
        overview.addWidget(self._when)
        buttons = QHBoxLayout()
        self._buttons = {}
        for status, text, tip, style in (
            ("acknowledged", "Acknowledge", "Mark as seen", "action-sm-accent"),
            ("snoozed", "Snooze 1 h", "Hide it for an hour", "action-sm"),
            ("dismissed", "Dismiss", "Hide it; still listed under All", "action-destructive"),
            ("active", "Reopen", "Make it active again", "action-sm"),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.setProperty("class", style)
            button.clicked.connect(lambda _=False, s=status: self._set_status(s))
            buttons.addWidget(button)
            self._buttons[status] = button
        buttons.addStretch()
        overview.addLayout(buttons)
        layout.addWidget(self._overview)

        self._cause, cause = card("Why, and what to do")
        self._bars = ContributionBars()
        cause.addWidget(self._bars)
        self._actions = label("", wrap=True)
        cause.addWidget(self._actions)
        self._history = label("", "subtitle", wrap=True)
        cause.addWidget(self._history)
        layout.addWidget(self._cause)

        self._trend, trend = card()
        self._trend_title = label("", "section-header")
        trend.addWidget(self._trend_title)
        self._plot = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem()})
        self._plot.setFixedHeight(170)
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.setMenuEnabled(False)
        self._plot.hideButtons()
        self._plot.showGrid(x=False, y=True, alpha=0.15)
        self._plot.getAxis("left").setWidth(40)
        self._curve = self._plot.plot()
        self._marker = pg.InfiniteLine(angle=90)
        self._plot.addItem(self._marker)
        trend.addWidget(self._plot)
        layout.addWidget(self._trend)

        self._metrics, metrics = card("System at that moment")
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        self._metric_labels = {}
        for i, key in enumerate(("CPU", "RAM", "System drive", "GPU",
                                 "Processes", "Most memory")):
            row, col = divmod(i, 3)
            box = QVBoxLayout()
            box.setSpacing(0)
            box.addWidget(label(key, "subtitle"))
            self._metric_labels[key] = label("--")
            box.addWidget(self._metric_labels[key])
            grid.addLayout(box, row, col)
        metrics.addLayout(grid)
        layout.addWidget(self._metrics)

        outlook_card, outlook = card("Outlook")
        self._outlook = label("", wrap=True)
        outlook.addWidget(self._outlook)
        layout.addWidget(outlook_card)
        layout.addStretch()
        scroll.setWidget(page)
        return scroll

    # ------------------------------------------------------------------
    # List
    # ------------------------------------------------------------------

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._last_outlook = 0.0
        self.refresh()

    def apply_theme(self) -> None:
        self._list.viewport().update()
        self._show_details(self._selected)

    def refresh(self) -> None:
        """Reload the list, keeping the selection. Skipped while hidden."""
        if not self.isVisible():
            return
        if time.monotonic() - self._last_outlook > 60:
            self._last_outlook = time.monotonic()
            self._refresh_outlook()

        anomalies = self._db.get_recent_anomalies(limit=300)
        if self._status_filter.currentText() == "Active":
            anomalies = [a for a in anomalies if a["status"] == "active"]
        severity = self._severity_filter.currentText()
        if self._severity_filter.currentIndex():
            anomalies = [a for a in anomalies if a["severity"] == severity]

        ids = tuple((a["id"], a["status"]) for a in anomalies)
        if ids == self._shown_ids:
            return
        self._shown_ids = ids
        self._fill_list(anomalies)

    def _fill_list(self, anomalies: List[Dict]) -> None:
        wanted = self._selected["id"] if self._selected else None
        scroll = self._list.verticalScrollBar().value()
        current = None
        with QSignalBlocker(self._list):
            self._list.clear()
            last_date = None
            for a in anomalies:
                day = datetime.fromisoformat(a["timestamp"]).date()
                if day != last_date:
                    header = QListWidgetItem(day.strftime("%A, %d %B %Y"))
                    header.setFlags(Qt.NoItemFlags)
                    self._list.addItem(header)
                    last_date = day
                item = QListWidgetItem()
                item.setData(Qt.UserRole, a)
                self._list.addItem(item)
                if a["id"] == wanted or (current is None and wanted is None):
                    current = item
            if current is None and anomalies:
                current = self._list.item(1)
            if current is not None:
                self._list.setCurrentItem(current)
        self._list.verticalScrollBar().setValue(scroll)
        self._show_details(current.data(Qt.UserRole) if current else None)

        self._list.setVisible(bool(anomalies))
        self._empty.setVisible(not anomalies)
        self._empty.setText(
            "Still learning what is normal for this PC.\nAnomalies will appear here."
            if self._engine.is_learning else "No anomalies to show.")
        self._count.setText(f"{len(anomalies)} shown")

        groups = [g for g in correlate_incidents(anomalies, gap_seconds=300) if g["count"] > 1]
        self._incidents.setVisible(bool(groups))
        if groups:
            latest = groups[0]
            when = datetime.fromisoformat(latest["start"])
            text = (f"{latest['count']} anomalies within "
                    f"{format_duration(latest['duration_s'])} on {when:%d %b at %H:%M} "
                    "probably share a cause")
            if config.ENABLE_MULTI_METRIC_CORRELATION and latest["cross_metric_summary"]:
                text += f": {latest['cross_metric_summary']}"
            self._incidents.setText(text + ".")

    def select_anomaly(self, anomaly_id: int) -> None:
        """Show a specific anomaly, relaxing the filters if they hide it."""
        for _attempt in range(2):
            for i in range(self._list.count()):
                data = self._list.item(i).data(Qt.UserRole)
                if data and data["id"] == anomaly_id:
                    self._list.setCurrentRow(i)
                    self._list.scrollToItem(self._list.item(i))
                    return
            with QSignalBlocker(self._severity_filter):
                self._severity_filter.setCurrentIndex(0)
            with QSignalBlocker(self._status_filter):
                self._status_filter.setCurrentText("All")
            self.refresh()

    # ------------------------------------------------------------------
    # Details
    # ------------------------------------------------------------------

    def _set_status(self, status: str) -> None:
        if not self._selected:
            return
        until = None
        if status == "snoozed":
            until = (datetime.now() + timedelta(hours=1)).isoformat()
        self._db.update_anomaly_status(self._selected["id"], status, snoozed_until=until)
        self.refresh()
        self.status_changed.emit()

    def _show_details(self, anomaly: Optional[Dict]) -> None:
        self._selected = anomaly
        for widget in (self._overview, self._cause, self._trend, self._metrics):
            widget.setVisible(anomaly is not None)
        if anomaly is None:
            return

        when = datetime.fromisoformat(anomaly["timestamp"])
        self._title.setText(f"{anomaly['severity']} severity")
        self._title.setStyleSheet(
            f"color: {severity_color(anomaly['severity'])}; font-size: 14pt; font-weight: bold;")
        self._score.setText(f"Score {anomaly['anomaly_score'] or 0:.2f}")
        self._score.setToolTip(
            "0 to 1. Combines the learned model "
            f"({config.ANOMALY_WEIGHT_ISO:.0%}), distance from normal "
            f"({config.ANOMALY_WEIGHT_Z:.0%}), a model for this time of day "
            f"({config.ANOMALY_WEIGHT_CONTEXT:.0%}) and the recent trend "
            f"({config.ANOMALY_WEIGHT_TREND:.0%}).\n"
            f"High from {config.SEVERITY_HIGH:.2f}, medium from {config.SEVERITY_MEDIUM:.2f}.")
        self._what.setText(describe_anomaly(anomaly))
        details = [when.strftime("%A, %d %B %Y at %H:%M:%S")]
        if anomaly["duration_s"]:
            details.append(f"lasted {format_duration(anomaly['duration_s'])}")
        if anomaly["status"] != "active":
            details.append(anomaly["status"])
        self._when.setText("  ·  ".join(details))
        for status, button in self._buttons.items():
            button.setVisible((anomaly["status"] == "active") != (status == "active"))

        cause = self._root_cause(anomaly)
        contributors = [c for c in cause.get("contributors", []) if abs(c.get("z", 0)) >= 0.5]
        self._bars.set_items(contributors)
        self._bars.setVisible(bool(contributors))
        self._actions.setText("\n".join(f"•  {a}" for a in cause.get("actions", [])))
        self._show_history(contributors)
        self._show_trend(when, contributors[0]["metric"] if contributors else "disk_percent")
        self._show_metrics(anomaly["timestamp"])

    def _root_cause(self, anomaly: Dict) -> Dict:
        """The explanation stored at detection time; recomputed only for old
        rows without one, from the data *before* the event."""
        try:
            stored = json.loads(anomaly.get("root_cause_json") or "{}")
        except ValueError:
            stored = {}
        if stored:
            return stored
        when = datetime.fromisoformat(anomaly["timestamp"])
        rows = self._db.get_metrics_in_range(
            (when - timedelta(days=config.ROLLING_BASELINE_DAYS)).isoformat(),
            anomaly["timestamp"])
        if len(rows) < 30:
            return {}
        analyzer = RootCauseAnalyzer()
        analyzer.compute_baseline(rows[:-1])
        return analyzer.interpret(analyzer.analyze_event(rows[-1]))

    def _show_history(self, contributors: List[Dict]) -> None:
        history = RootCauseAnalyzer._enrich_with_history(self._db, contributors)
        parts = [f"{history.get('anomaly_frequency_24h', 0)} anomalies in the last 24 hours, "
                 f"{history.get('anomaly_frequency_7d', 0)} in the last 7 days."]
        if history.get("peak_hour_count", 0) >= 3:
            parts.append(f"Most happen around {history['peak_hour']:02d}:00.")
        self._history.setText(" ".join(parts))

    def _show_trend(self, when: datetime, metric: str) -> None:
        rows = [r for r in self._db.get_metrics_in_range(
                    (when - _TREND_BEFORE).isoformat(), (when + _TREND_AFTER).isoformat())
                if r[metric] is not None]
        self._trend.setVisible(len(rows) >= 5)
        if len(rows) < 5:
            return
        palette = colors()
        name, color = ContributionBars.NAMES[metric]
        self._trend_title.setText(f"{name} around the event")
        self._plot.setBackground(palette["bg_surface"])
        for side in ("left", "bottom"):
            self._plot.getAxis(side).setPen(palette["chart_grid"])
            self._plot.getAxis(side).setTextPen(palette["text_dim"])
        self._curve.setData([datetime.fromisoformat(r["timestamp"]).timestamp() for r in rows],
                            [r[metric] for r in rows], pen=pg.mkPen(palette[color], width=2))
        if metric.endswith("_percent"):
            self._plot.setYRange(0, 100, padding=0.03)
        else:
            self._plot.enableAutoRange(axis="y")
        self._marker.setPos(when.timestamp())
        self._marker.setPen(pg.mkPen(palette["red"], width=1.5, style=Qt.DashLine))

    def _show_metrics(self, timestamp: str) -> None:
        row = self._db.get_metrics_by_timestamp(timestamp)
        self._metrics.setVisible(row is not None)
        if row is None:
            return

        def percent(key):
            return "N/A" if row[key] is None else f"{row[key]:.1f}%"

        top = row["top_process_name"]
        if top and row["top_process_memory_mb"]:
            top += f" ({row['top_process_memory_mb'] / 1024:.1f} GB)"
        for key, text in {
            "CPU": percent("cpu_percent"), "RAM": percent("ram_percent"),
            "System drive": percent("disk_percent"), "GPU": percent("gpu_percent"),
            "Processes": str(row["process_count"]), "Most memory": top or "unknown",
        }.items():
            self._metric_labels[key].setText(text)

    def _refresh_outlook(self) -> None:
        limit = config.DISK_THRESHOLD_PERCENT
        disk = estimate_time_to_threshold(self._db)
        hours, current = disk["hours_until_threshold"], disk["current"]
        if hours is not None:
            lines = [f"System drive: at the current rate it reaches {limit:.0f}% in about "
                     f"{format_duration(hours * 3600)}."]
        elif current is not None and current >= limit:
            lines = [f"System drive: already at {current:.0f}%, above the {limit:.0f}% limit."]
        else:
            lines = ["System drive: no steady growth."]

        now = datetime.now()
        rows = self._db.get_metrics_in_range(
            (now - timedelta(hours=1)).isoformat(), now.isoformat())
        leak = detect_memory_leak([r["ram_percent"] for r in rows])
        if leak["leak_detected"]:
            text = "Memory: use has been climbing steadily, which can mean a leak."
            if leak["estimated_hours_to_critical"]:
                eta = format_duration(leak["estimated_hours_to_critical"] * 3600)
                text += f" It would reach 95% in about {eta}."
            lines.append(text)
        else:
            lines.append("Memory: no sign of a leak in the last hour.")
        for proc in self._engine.snapshot().get("process_anomalies", []):
            lines.append(f"{proc['name']}: {proc['memory_mb'] / 1024:.1f} GB of memory, "
                         f"usually {proc['baseline_memory_mb'] / 1024:.1f} GB.")
        self._outlook.setText("\n".join(lines))


__all__ = ["InsightsTab"]
