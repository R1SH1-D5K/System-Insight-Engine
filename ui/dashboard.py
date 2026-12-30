"""Dashboard tab: what is happening on this PC right now."""

from __future__ import annotations

import platform
from datetime import datetime, timedelta
from typing import Dict, List

import psutil
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

import config
from analysis.root_cause import describe_anomaly
from ui.theme import colors, severity_color
from ui.widgets import (
    HealthGauge, MetricCard, SeverityLegend, card, format_duration, label,
)

_METRICS = (("cpu_percent", "CPU", "card_cpu"), ("ram_percent", "RAM", "card_ram"),
            ("disk_percent", "System drive", "card_disk"),
            ("gpu_percent", "GPU", "card_gpu"))


def _table(headers: List[str], stretch: int) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(30)
    table.setShowGrid(False)
    table.setFocusPolicy(Qt.NoFocus)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    header = table.horizontalHeader()
    header.setHighlightSections(False)
    header.setSectionResizeMode(QHeaderView.ResizeToContents)
    header.setSectionResizeMode(stretch, QHeaderView.Stretch)
    for col in range(len(headers)):
        align = Qt.AlignLeft if col <= stretch else Qt.AlignRight
        table.horizontalHeaderItem(col).setTextAlignment(align | Qt.AlignVCenter)
    return table


class DashboardTab(QWidget):
    report_requested = Signal()
    export_requested = Signal()
    health_clicked = Signal()
    anomaly_activated = Signal(int)

    def __init__(self, engine) -> None:
        super().__init__()
        self._engine = engine
        self._db = engine.db
        self._shown_sample = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(12)

        # Health and metrics
        top = QHBoxLayout()
        top.setSpacing(12)
        self.gauge = HealthGauge()
        self.gauge.clicked.connect(self.health_clicked)
        top.addWidget(self.gauge)
        self.cards: Dict[str, MetricCard] = {}
        for key, title, color in _METRICS:
            self.cards[key] = MetricCard(title, color)
            top.addWidget(self.cards[key], 1)
        root.addLayout(top)

        # Status and actions
        status_card, status_layout = card()
        row = QHBoxLayout()
        text = QVBoxLayout()
        text.setSpacing(4)
        self._headline = label("Collecting the first sample…", "section-header", wrap=True)
        self._advice = label("", "status-reason", wrap=True)
        text.addWidget(self._headline)
        text.addWidget(self._advice)
        row.addLayout(text, 1)
        self.report_button = QPushButton("Generate report")
        self.report_button.setToolTip("Create a PDF report (Ctrl+R)")
        self.report_button.clicked.connect(self.report_requested)
        export = QPushButton("Export data")
        export.setToolTip("Save metrics as CSV or JSON (Ctrl+E)")
        export.setProperty("class", "secondary")
        export.clicked.connect(self.export_requested)
        row.addWidget(self.report_button)
        row.addWidget(export)
        status_layout.addLayout(row)
        root.addWidget(status_card)

        # Processes and recent anomalies
        middle = QHBoxLayout()
        middle.setSpacing(12)
        proc_card, proc_layout = card("Busiest applications")
        self._processes = _table(["Application", "CPU", "Memory"], stretch=0)
        self._processes.setSelectionMode(QAbstractItemView.NoSelection)
        proc_layout.addWidget(self._processes)
        middle.addWidget(proc_card, 4)

        recent_card, recent_layout = card()
        head = QHBoxLayout()
        head.addWidget(label("Recent anomalies", "section-header"))
        head.addStretch()
        head.addWidget(SeverityLegend())
        recent_layout.addLayout(head)
        self._recent = _table(["When", "What happened", "Score"], stretch=1)
        self._recent.setCursor(Qt.PointingHandCursor)
        self._recent.setToolTip("Click a row to open it in Insights")
        self._recent.cellClicked.connect(self._on_recent_clicked)
        recent_layout.addWidget(self._recent)
        self._recent_empty = label("", "status-reason", wrap=True)
        recent_layout.addWidget(self._recent_empty, 1, Qt.AlignTop)
        middle.addWidget(recent_card, 6)
        root.addLayout(middle, 1)

        self._system = label("", "subtitle")
        root.addWidget(self._system)
        self._preload_sparklines()
        self.refresh()

    def _preload_sparklines(self) -> None:
        """Show the last few minutes straight away if we have them."""
        now = datetime.now()
        rows = self._db.get_metrics_in_range(
            (now - timedelta(minutes=5)).isoformat(), now.isoformat())
        for key, widget in self.cards.items():
            widget.sparkline.set_values([r[key] for r in rows if r[key] is not None])

    def apply_theme(self) -> None:
        for widget in self.cards.values():
            widget.apply_colors()
        self.refresh()

    # ------------------------------------------------------------------

    def refresh(self) -> None:
        self._refresh_recent()
        snap = self._engine.snapshot()
        if not snap:
            return
        if snap["timestamp"] != self._shown_sample:
            self._shown_sample = snap["timestamp"]
            for key, widget in self.cards.items():
                if snap[key] is not None:
                    widget.sparkline.add_value(snap[key])
        self._refresh_cards(snap)
        self._refresh_status(snap)
        self._refresh_processes(snap)

    def _refresh_cards(self, snap: Dict) -> None:
        memory = psutil.virtual_memory().total / 1024 ** 3
        drives = "   ".join(f"{p['mountpoint'].rstrip(chr(92))} {p['percent']:.0f}%"
                            for p in snap["disk_partitions"])
        gpu_name = (snap["gpu_name"] or "").replace("NVIDIA ", "")
        subtitles = {
            "cpu_percent": f"{psutil.cpu_count()} logical cores",
            "ram_percent": f"{memory * snap['ram_percent'] / 100:.1f} of {memory:.1f} GB",
            "disk_percent": drives,
            "gpu_percent": gpu_name or (
                "No NVIDIA GPU found" if config.ENABLE_GPU_MONITORING else "Turned off"),
        }
        for key, widget in self.cards.items():
            widget.set_percent(snap[key], subtitles[key])
        self.cards["disk_percent"].setToolTip("\n".join(
            f"{p['mountpoint']}  {p['free_gb']:.0f} GB free of {p['total_gb']:.0f} GB"
            for p in snap["disk_partitions"]))

    def _refresh_status(self, snap: Dict) -> None:
        health = snap["health"]
        self.gauge.set_score(health["health_score"], health["status"])
        advice = self._build_advice(snap)
        reason = health["reason"]
        self._headline.setText(reason[0].upper() + reason[1:])
        if not advice:
            advice = ["Learning what is normal for this PC; anomaly detection starts "
                      "after about 10 minutes of data."
                      if self._engine.is_learning else "Nothing needs your attention."]
        self._advice.setText("\n".join(advice))
        uptime = datetime.now().timestamp() - psutil.boot_time()
        self._system.setText(
            f"{platform.system()} {platform.release()}   ·   "
            f"up {format_duration(uptime)}   ·   {snap['process_count']} processes")

    @staticmethod
    def _build_advice(snap: Dict) -> List[str]:
        advice = []
        busiest = max(snap["processes"], key=lambda p: p["cpu_percent"], default=None)
        if snap["cpu_percent"] >= config.UI_THRESHOLD_WARNING and busiest:
            advice.append(f"{busiest['name']} is using the most CPU "
                          f"({busiest['cpu_percent']:.0f}%).")
        if snap["ram_percent"] >= config.UI_THRESHOLD_WARNING and snap["processes"]:
            top = snap["processes"][0]
            advice.append(f"{top['name']} is using the most memory "
                          f"({top['memory_mb'] / 1024:.1f} GB). Closing it would free the most.")
        for part in snap["disk_partitions"]:
            if part["percent"] >= config.UI_THRESHOLD_CRITICAL - 5:
                advice.append(f"Drive {part['mountpoint'].rstrip(chr(92))} is "
                              f"{part['percent']:.0f}% full ({part['free_gb']:.0f} GB left).")
        for proc in snap["process_anomalies"][:2]:
            advice.append(f"{proc['name']} is using {proc['memory_mb'] / 1024:.1f} GB; "
                          f"it usually uses {proc['baseline_memory_mb'] / 1024:.1f} GB.")
        return advice

    def _refresh_processes(self, snap: Dict) -> None:
        busiest = sorted(snap["processes"],
                         key=lambda p: (p["cpu_percent"], p["memory_mb"]), reverse=True)[:12]
        self._processes.setRowCount(len(busiest))
        for row, proc in enumerate(busiest):
            name = proc["name"] + (f"  ({proc['count']})" if proc["count"] > 1 else "")
            memory = proc["memory_mb"]
            cells = (name, f"{proc['cpu_percent']:.1f}%",
                     f"{memory / 1024:.1f} GB" if memory >= 1024 else f"{memory:.0f} MB")
            for col, text in enumerate(cells):
                self._set_cell(self._processes, row, col, text, right=col > 0)

    def _refresh_recent(self) -> None:
        anomalies = [a for a in self._db.get_recent_anomalies(limit=30)
                     if a["status"] != "dismissed"][:12]
        self._recent.setVisible(bool(anomalies))
        self._recent_empty.setVisible(not anomalies)
        self._recent_empty.setText("No anomalies recorded.")
        self._recent.setRowCount(len(anomalies))
        today = datetime.now().date()
        for row, a in enumerate(anomalies):
            when = datetime.fromisoformat(a["timestamp"])
            text = when.strftime("%H:%M" if when.date() == today else "%d %b %H:%M")
            self._set_cell(self._recent, row, 0, f"●  {text}", color=severity_color(a["severity"]))
            self._recent.item(row, 0).setData(Qt.UserRole, a["id"])
            self._set_cell(self._recent, row, 1, describe_anomaly(a))
            self._set_cell(self._recent, row, 2, f"{a['anomaly_score'] or 0:.2f}", right=True)

    @staticmethod
    def _set_cell(table, row, col, text, right=False, color=None) -> None:
        item = table.item(row, col)
        if item is None:
            item = QTableWidgetItem()
            table.setItem(row, col, item)
        item.setText(text)
        item.setTextAlignment((Qt.AlignRight if right else Qt.AlignLeft) | Qt.AlignVCenter)
        item.setForeground(QColor(color or colors()["text"]))

    def _on_recent_clicked(self, row: int, _col: int) -> None:
        self._recent.clearSelection()
        self.anomaly_activated.emit(self._recent.item(row, 0).data(Qt.UserRole))
