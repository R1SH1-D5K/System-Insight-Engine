"""
Main Window — PySide6 UI for System Insight Engine.

Tabs:
  1. Dashboard  – metric cards, circular health gauge, anomaly counts, report/export buttons.
  2. Timeline   – CPU/RAM/Disk/GPU chart with baseline bands, density shading, clickable markers.
  3. Insights   – anomaly list with root-cause bar chart, forecasts, process anomalies, actions.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import psutil

from PySide6.QtWidgets import (
    QMainWindow, QTabWidget, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QGridLayout, QFrame, QListWidget, QListWidgetItem, QSplitter,
    QPushButton, QComboBox, QProgressBar, QMessageBox, QScrollArea,
    QStatusBar, QFileDialog, QToolTip, QApplication,
    QSystemTrayIcon, QMenu,
)
from PySide6.QtCore import Qt, QTimer, Signal, QObject, QRectF
from PySide6.QtGui import (
    QFont, QColor, QPainter, QPen, QBrush, QConicalGradient,
    QKeySequence, QAction, QIcon, QPixmap, QShortcut,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

if TYPE_CHECKING:
    from database.db_manager import DatabaseManager

logger = logging.getLogger("system_insight_engine")


# ---- Helper signal bridge (thread → UI) --------------------------------

class _SignalBridge(QObject):
    """Emit signals from background threads to safely update the UI."""
    report_done = Signal(str)   # path
    report_error = Signal(str)  # error message
    health_ready = Signal(dict)


# ---- Circular health gauge widget --------------------------------------

class _HealthGauge(QWidget):
    """Custom circular gauge that paints a 0-100 health score as a ring."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._score: float = 100.0
        self._status: str = "Stable"
        self.setFixedSize(180, 180)

    def set_score(self, score: float, status: str = ""):
        self._score = max(0.0, min(100.0, score))
        if status:
            self._status = status
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        size = min(self.width(), self.height())
        margin = 14
        rect = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)

        # Background ring (track)
        pen = QPen(QColor("#e0e0e0"), 12)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawArc(rect, 0, 360 * 16)

        # Colored arc
        if self._score >= 70:
            color = QColor("#27ae60")
        elif self._score >= 40:
            color = QColor("#f39c12")
        else:
            color = QColor("#e74c3c")

        pen = QPen(color, 12)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        span = int(self._score / 100.0 * 360 * 16)
        painter.drawArc(rect, 90 * 16, -span)  # start from top, clockwise

        # Center score text
        painter.setPen(QPen(color))
        font = QFont()
        font.setPointSize(28)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(rect, Qt.AlignCenter, f"{int(self._score)}")

        # Status label below score
        font.setPointSize(10)
        font.setBold(False)
        painter.setFont(font)
        status_rect = QRectF(rect.left(), rect.center().y() + 20,
                             rect.width(), 30)
        painter.drawText(status_rect, Qt.AlignHCenter | Qt.AlignTop, self._status)
        painter.end()


# ---- Metric card widget -------------------------------------------------

class _MetricCard(QFrame):
    """Styled card showing a metric name, large value, and optional subtitle."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)
        self.setStyleSheet("""
            _MetricCard {
                background: #ffffff;
                border: 1px solid #dcdde1;
                border-radius: 8px;
                padding: 8px;
            }
        """)
        self.setMinimumWidth(160)
        self.setMaximumWidth(240)

        layout = QVBoxLayout()
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        self._title = QLabel(title)
        title_font = QFont()
        title_font.setPointSize(9)
        self._title.setFont(title_font)
        self._title.setStyleSheet("color: #636e72;")
        self._title.setAlignment(Qt.AlignCenter)

        self._value = QLabel("--")
        value_font = QFont()
        value_font.setPointSize(22)
        value_font.setBold(True)
        self._value.setFont(value_font)
        self._value.setAlignment(Qt.AlignCenter)

        self._subtitle = QLabel("")
        sub_font = QFont()
        sub_font.setPointSize(8)
        self._subtitle.setFont(sub_font)
        self._subtitle.setStyleSheet("color: #95a5a6;")
        self._subtitle.setAlignment(Qt.AlignCenter)

        layout.addWidget(self._title)
        layout.addWidget(self._value)
        layout.addWidget(self._subtitle)
        self.setLayout(layout)

    def set_value(self, text: str, subtitle: str = ""):
        self._value.setText(text)
        if subtitle:
            self._subtitle.setText(subtitle)

    def set_color(self, color: str):
        self._value.setStyleSheet(f"color: {color};")


class MainWindow(QMainWindow):
    def __init__(self, database_manager: Optional["DatabaseManager"] = None):
        super().__init__()
        self.setWindowTitle("System Insight Engine")
        self.setGeometry(100, 100, 1200, 800)

        self.database_manager = database_manager

        # Internal state
        self._timeline_minutes: int = 60  # default window
        self._health_info: Dict = {}
        self._last_toast_status: str = "Stable"  # prevent repeated toasts

        # Signal bridge for background → UI communication
        self._bridge = _SignalBridge()
        self._bridge.report_done.connect(self._on_report_done)
        self._bridge.report_error.connect(self._on_report_error)
        self._bridge.health_ready.connect(self._on_health_ready)

        # System-tray icon for toast notifications
        self._tray_icon = self._setup_tray_icon()

        # Central tabs
        self.tab_widget = QTabWidget()
        self.setCentralWidget(self.tab_widget)

        self.create_dashboard_tab()
        self.create_timeline_tab()
        self.create_insights_tab()

        self.tab_widget.currentChanged.connect(self.on_tab_changed)

        # Status bar
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_monitor_label = QLabel("Monitoring: active")
        self._status_last_sample = QLabel("Last sample: --")
        self._status_overhead = QLabel("Overhead: -- CPU, -- MB")
        self._status_bar.addWidget(self._status_monitor_label)
        self._status_bar.addWidget(QLabel(" | "))
        self._status_bar.addWidget(self._status_last_sample)
        self._status_bar.addPermanentWidget(self._status_overhead)

        # Keyboard shortcuts
        QShortcut(QKeySequence("Ctrl+1"), self, lambda: self.tab_widget.setCurrentIndex(0))
        QShortcut(QKeySequence("Ctrl+2"), self, lambda: self.tab_widget.setCurrentIndex(1))
        QShortcut(QKeySequence("Ctrl+3"), self, lambda: self.tab_widget.setCurrentIndex(2))
        QShortcut(QKeySequence("Ctrl+R"), self, self._generate_report)
        QShortcut(QKeySequence("F5"), self, self._force_refresh)

        # Timers
        self.dashboard_timer = QTimer(self)
        self.dashboard_timer.setInterval(5000)
        self.dashboard_timer.timeout.connect(self.refresh_dashboard)
        self.dashboard_timer.start()

        self.timeline_timer = QTimer(self)
        self.timeline_timer.setInterval(5000)
        self.timeline_timer.timeout.connect(self.update_timeline)
        self.timeline_timer.start()

        # Health computation timer (every 15 s)
        self.health_timer = QTimer(self)
        self.health_timer.setInterval(15000)
        self.health_timer.timeout.connect(self._compute_health_bg)
        self.health_timer.start()

        # Self-monitoring overhead timer (every 10 s)
        self._overhead_timer = QTimer(self)
        self._overhead_timer.setInterval(10000)
        self._overhead_timer.timeout.connect(self._update_overhead)
        self._overhead_timer.start()
        self._own_process = psutil.Process(os.getpid())

        # Initial refresh
        self.refresh_dashboard()
        self._compute_health_bg()
        self._update_overhead()

    def _force_refresh(self):
        """Force refresh all panels (F5)."""
        self.refresh_dashboard()
        self.update_timeline()
        self._compute_health_bg()
        self.refresh_anomaly_list()

    def _update_overhead(self):
        """Measure and display self-monitoring overhead."""
        try:
            cpu = self._own_process.cpu_percent(interval=None)
            mem = self._own_process.memory_info().rss / (1024 * 1024)
            self._status_overhead.setText(
                f"Overhead: {cpu:.1f}% CPU, {mem:.0f} MB"
            )
        except Exception:
            pass

    # ==================================================================
    # System tray / toast notifications
    # ==================================================================

    def _setup_tray_icon(self) -> Optional[QSystemTrayIcon]:
        """Create a system-tray icon for toast notifications."""
        if not QSystemTrayIcon.isSystemTrayAvailable():
            logger.info("System tray not available — toast notifications disabled.")
            return None

        # Create a simple coloured icon programmatically (no external file needed)
        pix = QPixmap(64, 64)
        pix.fill(QColor("#27ae60"))
        icon = QIcon(pix)

        tray = QSystemTrayIcon(icon, self)
        tray.setToolTip("System Insight Engine")

        # Context menu
        menu = QMenu()
        show_action = menu.addAction("Show Window")
        show_action.triggered.connect(self._tray_show_window)
        quit_action = menu.addAction("Quit")
        quit_action.triggered.connect(QApplication.quit)
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        return tray

    def _tray_show_window(self):
        self.showNormal()
        self.activateWindow()

    def _on_tray_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._tray_show_window()

    def _show_toast(self, title: str, message: str, severity: str = "info"):
        """Display a Windows toast notification via the tray icon."""
        if self._tray_icon is None:
            return
        icon_type = {
            "critical": QSystemTrayIcon.MessageIcon.Critical,
            "warning": QSystemTrayIcon.MessageIcon.Warning,
            "info": QSystemTrayIcon.MessageIcon.Information,
        }.get(severity, QSystemTrayIcon.MessageIcon.Information)
        self._tray_icon.showMessage(title, message, icon_type, 5000)

    # ==================================================================
    # Dashboard
    # ==================================================================

    def create_dashboard_tab(self):
        dashboard_widget = QWidget()
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 16, 20, 12)
        main_layout.setSpacing(12)

        # ---- Top: 4 metric cards ----
        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(14)

        self.cpu_card = _MetricCard("CPU")
        self.ram_card = _MetricCard("RAM")
        self.disk_card = _MetricCard("Disk")
        self.gpu_card = _MetricCard("GPU")

        for card in (self.cpu_card, self.ram_card, self.disk_card, self.gpu_card):
            cards_layout.addWidget(card)
        main_layout.addLayout(cards_layout)

        # ---- Middle row: health gauge (left) + summary card (right) ----
        mid_layout = QHBoxLayout()
        mid_layout.setSpacing(18)

        # Left: circular health gauge
        gauge_container = QVBoxLayout()
        gauge_container.setAlignment(Qt.AlignCenter)
        self.health_gauge = _HealthGauge()
        gauge_label = QLabel("System Health")
        gauge_label.setAlignment(Qt.AlignCenter)
        gfont = QFont(); gfont.setBold(True); gfont.setPointSize(10)
        gauge_label.setFont(gfont)
        gauge_container.addWidget(self.health_gauge, alignment=Qt.AlignCenter)
        gauge_container.addWidget(gauge_label)
        mid_layout.addLayout(gauge_container)

        # Right: summary info card
        summary_card = QFrame()
        summary_card.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)
        summary_card.setStyleSheet("""
            QFrame {
                background: #ffffff;
                border: 1px solid #dcdde1;
                border-radius: 8px;
                padding: 10px;
            }
        """)
        summary_layout = QVBoxLayout()
        summary_layout.setSpacing(6)

        self.anomaly_today_label = QLabel("Anomalies today: 0")
        self.anomaly_hour_label = QLabel("Last hour: 0")
        self.process_label = QLabel("Running Processes: --")
        self.top_process_label = QLabel("Top Process: --")
        self.health_reason_label = QLabel("Status: system operating normally")
        self.health_reason_label.setWordWrap(True)
        self.health_reason_label.setStyleSheet("color: #636e72;")

        for lbl in (self.anomaly_today_label, self.anomaly_hour_label,
                     self.process_label, self.top_process_label,
                     self.health_reason_label):
            summary_layout.addWidget(lbl)

        summary_card.setLayout(summary_layout)
        mid_layout.addWidget(summary_card, stretch=1)
        main_layout.addLayout(mid_layout)

        # ---- Bottom: action buttons ----
        btn_layout = QHBoxLayout()
        btn_layout.setAlignment(Qt.AlignCenter)
        btn_layout.setSpacing(12)

        self.report_btn = QPushButton("📄 Generate Report  (Ctrl+R)")
        self.report_btn.setFixedWidth(230)
        self.report_btn.setFixedHeight(34)
        self.report_btn.clicked.connect(self._generate_report)
        btn_layout.addWidget(self.report_btn)

        self.export_btn = QPushButton("📊 Export Data")
        self.export_btn.setFixedWidth(160)
        self.export_btn.setFixedHeight(34)
        self.export_btn.clicked.connect(self._export_data)
        btn_layout.addWidget(self.export_btn)

        main_layout.addLayout(btn_layout)
        main_layout.addStretch()

        dashboard_widget.setLayout(main_layout)
        self.tab_widget.addTab(dashboard_widget, "Dashboard")

    def refresh_dashboard(self):
        metrics = None
        if self.database_manager:
            try:
                metrics = self.database_manager.get_latest_metrics()
            except Exception:
                metrics = None

        if metrics:
            cpu = metrics["cpu_percent"]
            ram = metrics["ram_percent"]
            disk = metrics["disk_percent"]

            self.cpu_card.set_value(f"{cpu:.1f}%")
            self.ram_card.set_value(f"{ram:.1f}%")
            self.disk_card.set_value(f"{disk:.1f}%")

            # Color thresholds for cards
            for val, card in [(cpu, self.cpu_card), (ram, self.ram_card), (disk, self.disk_card)]:
                if val > 90:
                    card.set_color("#e74c3c")
                elif val > 75:
                    card.set_color("#f39c12")
                else:
                    card.set_color("#2d3436")

            self.process_label.setText(f"Running Processes: {metrics['process_count']}")

            if metrics.get("top_process_name"):
                mem_str = f" ({metrics['top_process_memory_mb']:.1f} MB)" if metrics.get("top_process_memory_mb") else ""
                self.top_process_label.setText(
                    f"Top Process: {metrics['top_process_name']}{mem_str}"
                )
            else:
                self.top_process_label.setText("Top Process: --")

            gpu_percent = metrics.get("gpu_percent")
            gpu_memory = metrics.get("gpu_memory_mb")
            gpu_name = metrics.get("gpu_name")

            if gpu_percent is not None:
                self.gpu_card.set_value(f"{gpu_percent:.1f}%",
                                        subtitle=gpu_name or "")
                if gpu_percent > 90:
                    self.gpu_card.set_color("#e74c3c")
                elif gpu_percent > 75:
                    self.gpu_card.set_color("#f39c12")
                else:
                    self.gpu_card.set_color("#2d3436")
            else:
                self.gpu_card.set_value("N/A", subtitle="Not detected")
                self.gpu_card.set_color("#95a5a6")

            # Status bar - last sample time
            try:
                ts = datetime.fromisoformat(metrics["timestamp"])
                self._status_last_sample.setText(
                    f"Last sample: {ts.strftime('%H:%M:%S')}"
                )
            except Exception:
                pass
        else:
            for card in (self.cpu_card, self.ram_card, self.disk_card, self.gpu_card):
                card.set_value("--")
                card.set_color("#95a5a6")
            self.process_label.setText("Running Processes: --")
            self.top_process_label.setText("Top Process: --")

        # Anomaly counts
        self._refresh_anomaly_counts()

    def _refresh_anomaly_counts(self):
        if not self.database_manager:
            return
        try:
            now = datetime.now()
            start_today = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
            start_hour = (now - timedelta(hours=1)).isoformat()
            end = now.isoformat()
            today = self.database_manager.get_anomalies_in_range(start_today, end)
            hour = self.database_manager.get_anomalies_in_range(start_hour, end)
            self.anomaly_today_label.setText(f"Anomalies today: {len(today)}")
            self.anomaly_hour_label.setText(f"Last hour: {len(hour)}")
        except Exception:
            pass

    # ==================================================================
    # Health gauge
    # ==================================================================

    def _compute_health_bg(self):
        """Compute health score in a background thread."""
        if not self.database_manager:
            return
        t = threading.Thread(target=self._health_worker, daemon=True)
        t.start()

    def _health_worker(self):
        try:
            from analysis.health_score import HealthScorer
            from analysis.predictive import cpu_risk_score
            from analysis.process_baseline import get_process_anomalies

            scorer = HealthScorer()
            now = datetime.now()
            start_hour = (now - timedelta(hours=1)).isoformat()
            end = now.isoformat()

            anomalies_hour = self.database_manager.get_anomalies_in_range(start_hour, end)
            anomaly_count = len(anomalies_hour)
            anomaly_density = min(1.0, anomaly_count / 20.0)  # 20 anomalies/h → density 1

            avg_score = 0.0
            if anomalies_hour:
                scores = [a.get("anomaly_score") or 0 for a in anomalies_hour]
                avg_score = sum(scores) / len(scores)

            trend = cpu_risk_score(anomaly_count, window_minutes=60)

            latest = self.database_manager.get_latest_metrics()
            disk_free = 100.0 - (latest.get("disk_percent") or 0) if latest else 100.0
            mem_pressure = (latest.get("ram_percent") or 0) / 100.0 if latest else 0.0

            # Compute actual process risk
            try:
                proc_anomalies = get_process_anomalies(self.database_manager)
                # Normalize: fraction of top-10 processes that are anomalous
                process_risk = min(1.0, len(proc_anomalies) / 5.0)
            except Exception:
                process_risk = 0.0

            result = scorer.compute(
                avg_anomaly_score=avg_score,
                trend_risk=trend,
                anomaly_density=anomaly_density,
                process_risk=process_risk,
                free_disk_pct=disk_free,
                mem_pressure=mem_pressure,
            )
            self._bridge.health_ready.emit(result)
        except Exception as exc:
            logger.debug("Health computation failed: %s", exc)

    def _on_health_ready(self, info: dict):
        self._health_info = info
        score = info.get("health_score", 100)
        status = info.get("status", "Stable")
        reason = info.get("reason", "system operating normally")
        self.health_gauge.set_score(score, status)
        self.health_reason_label.setText(f"Status: {reason}")

        # Update tray icon colour
        if self._tray_icon is not None:
            color = "#27ae60" if score >= 70 else ("#f39c12" if score >= 40 else "#e74c3c")
            pix = QPixmap(64, 64)
            pix.fill(QColor(color))
            self._tray_icon.setIcon(QIcon(pix))

        # Toast notification when status degrades
        severity_order = {"Stable": 0, "Elevated": 1, "Degraded": 2, "Critical": 3}
        prev = severity_order.get(self._last_toast_status, 0)
        curr = severity_order.get(status, 0)
        if curr > prev and curr >= 2:
            sev = "critical" if curr >= 3 else "warning"
            self._show_toast(
                f"System Health: {status}",
                f"Score dropped to {score:.0f}. {reason}",
                severity=sev,
            )
        self._last_toast_status = status

    # ==================================================================
    # Report generation
    # ==================================================================

    def _generate_report(self):
        self.report_btn.setEnabled(False)
        self.report_btn.setText("Generating...")
        t = threading.Thread(target=self._report_worker, daemon=True)
        t.start()

    def _report_worker(self):
        try:
            from reports.report_generator import DiagnosticReport, open_file_explorer
            rpt = DiagnosticReport(self.database_manager)
            path = rpt.generate(health_info=self._health_info)
            open_file_explorer(path)
            self._bridge.report_done.emit(str(path))
        except Exception as exc:
            self._bridge.report_error.emit(str(exc))

    def _on_report_done(self, path: str):
        self.report_btn.setEnabled(True)
        self.report_btn.setText("📄 Generate Report  (Ctrl+R)")
        QMessageBox.information(self, "Report Generated", f"Saved to:\n{path}")

    def _on_report_error(self, msg: str):
        self.report_btn.setEnabled(True)
        self.report_btn.setText("📄 Generate Report  (Ctrl+R)")
        QMessageBox.warning(self, "Report Error", f"Failed to generate report:\n{msg}")

    # ==================================================================
    # Export (JSON / CSV)
    # ==================================================================

    def _export_data(self):
        """Export recent metrics and anomalies to JSON or CSV."""
        if not self.database_manager:
            QMessageBox.warning(self, "Export", "No database connected.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Data", str(Path.home() / "system_insight_export"),
            "JSON Files (*.json);;CSV Files (*.csv)"
        )
        if not path:
            return

        try:
            metrics = self.database_manager.get_recent_metrics(limit=5000)
            anomalies = self.database_manager.get_recent_anomalies(limit=1000)

            if path.endswith(".csv"):
                with open(path, "w", newline="", encoding="utf-8") as f:
                    if metrics:
                        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
                        writer.writeheader()
                        writer.writerows(metrics)
                # Also write anomalies CSV alongside
                anom_path = path.replace(".csv", "_anomalies.csv")
                if anomalies:
                    with open(anom_path, "w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=list(anomalies[0].keys()))
                        writer.writeheader()
                        writer.writerows(anomalies)
            else:
                data = {
                    "exported_at": datetime.now().isoformat(),
                    "metrics_count": len(metrics),
                    "anomalies_count": len(anomalies),
                    "metrics": metrics,
                    "anomalies": anomalies,
                }
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, default=str)

            QMessageBox.information(self, "Export Complete", f"Data exported to:\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "Export Error", str(exc))

    # ==================================================================
    # Timeline
    # ==================================================================

    def create_timeline_tab(self):
        timeline_widget = QWidget()
        layout = QVBoxLayout()

        # Time-window selector
        selector_layout = QHBoxLayout()
        selector_layout.setAlignment(Qt.AlignLeft)
        selector_layout.addWidget(QLabel("Window:"))
        self.timeline_combo = QComboBox()
        self.timeline_combo.addItems(["15 min", "60 min", "6 hours", "24 hours"])
        self.timeline_combo.setCurrentIndex(1)
        self.timeline_combo.currentIndexChanged.connect(self._on_timeline_window_changed)
        selector_layout.addWidget(self.timeline_combo)
        layout.addLayout(selector_layout)

        # Chart
        self.timeline_fig = Figure(figsize=(8, 3.5))
        self.timeline_canvas = FigureCanvas(self.timeline_fig)
        self.timeline_ax = self.timeline_fig.add_subplot(111)

        # Connect click events for anomaly markers
        self.timeline_canvas.mpl_connect("button_press_event", self._on_timeline_click)

        layout.addWidget(self.timeline_canvas)
        timeline_widget.setLayout(layout)
        self.tab_widget.addTab(timeline_widget, "Timeline")
        self.update_timeline()

    def _on_timeline_window_changed(self, idx: int):
        mapping = {0: 15, 1: 60, 2: 360, 3: 1440}
        self._timeline_minutes = mapping.get(idx, 60)
        self.update_timeline()

    def update_timeline(self):
        if not self.database_manager:
            self.timeline_ax.clear()
            self.timeline_ax.text(0.5, 0.5, "No database available", ha="center", va="center")
            self.timeline_canvas.draw()
            return

        samples = self._timeline_minutes * 12  # 5-sec interval
        try:
            rows = self.database_manager.get_recent_metrics(limit=samples)
        except Exception:
            rows = []

        if not rows:
            self.timeline_ax.clear()
            self.timeline_ax.text(0.5, 0.5, "No data available", ha="center", va="center")
            self.timeline_canvas.draw()
            return

        times, cpu_vals, ram_vals, disk_vals, gpu_vals = [], [], [], [], []
        have_gpu = False
        for r in rows:
            try:
                t = datetime.fromisoformat(r["timestamp"])
            except Exception:
                continue
            times.append(t)
            cpu_vals.append(r.get("cpu_percent", 0) or 0)
            ram_vals.append(r.get("ram_percent", 0) or 0)
            disk_vals.append(r.get("disk_percent", 0) or 0)
            gp = r.get("gpu_percent")
            if gp is not None:
                have_gpu = True
            gpu_vals.append(gp if gp is not None else float("nan"))

        self.timeline_ax.clear()

        # Baseline bands (mean ± 1σ) — show what "normal" looks like
        if len(cpu_vals) > 10:
            import numpy as _np
            for vals, color, label in [
                (cpu_vals, "#3498db", "CPU"),
                (ram_vals, "#2ecc71", "RAM"),
            ]:
                arr = _np.array(vals)
                mean = float(_np.mean(arr))
                std = float(_np.std(arr))
                if std > 0.5:  # only show band if there's meaningful variance
                    self.timeline_ax.axhspan(
                        max(0, mean - std), min(100, mean + std),
                        alpha=0.06, color=color, zorder=0,
                    )

        self.timeline_ax.plot(times, cpu_vals, "-", label="CPU %", linewidth=1.2, color="#3498db")
        self.timeline_ax.plot(times, ram_vals, "-", label="RAM %", linewidth=1.0, color="#2ecc71", alpha=0.85)
        self.timeline_ax.plot(times, disk_vals, "-", label="Disk %", linewidth=1.0, color="#9b59b6", alpha=0.7)
        if have_gpu:
            self.timeline_ax.plot(times, gpu_vals, "-", label="GPU %", linewidth=1.0, color="#e67e22", alpha=0.85)

        self.timeline_ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        self.timeline_ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        for lbl in self.timeline_ax.get_xticklabels():
            lbl.set_rotation(45); lbl.set_ha("right")

        # Anomaly overlay
        self._anomaly_marker_map: List[Dict] = []
        try:
            start_iso = times[0].isoformat()
            end_iso = times[-1].isoformat()
            anomalies = self.database_manager.get_anomalies_in_range(start_iso, end_iso)

            if anomalies:
                y_min, y_max = self.timeline_ax.get_ylim()
                y_pos = y_max - (y_max - y_min) * 0.05
                color_map = {"High": "red", "Medium": "orange", "Low": "gold"}

                # Density shading: bucket anomalies into windows
                self._add_density_shading(times, anomalies, y_min, y_max)

                for a in anomalies:
                    try:
                        a_time = datetime.fromisoformat(a["timestamp"])
                    except Exception:
                        continue
                    color = color_map.get(a.get("severity", ""), "red")
                    self.timeline_ax.plot(
                        [a_time], [y_pos], "o", color=color, markersize=7, zorder=10
                    )
                    self._anomaly_marker_map.append({
                        "time": a_time, "y": y_pos, "anomaly": a
                    })
        except Exception:
            pass

        self.timeline_ax.set_ylabel("Usage (%)")
        self.timeline_ax.set_xlabel("Time")
        self.timeline_ax.legend(fontsize=8)
        self.timeline_fig.autofmt_xdate()
        self.timeline_fig.tight_layout()
        self.timeline_canvas.draw()

    def _add_density_shading(
        self,
        times: List[datetime],
        anomalies: List[Dict],
        y_min: float,
        y_max: float,
    ):
        """Add red background shading proportional to anomaly density."""
        if not times or not anomalies:
            return
        total_span = (times[-1] - times[0]).total_seconds() or 1
        bucket_seconds = max(60, total_span / 20)

        # Build buckets
        buckets: Dict[int, int] = {}
        for a in anomalies:
            try:
                a_time = datetime.fromisoformat(a["timestamp"])
            except Exception:
                continue
            offset = (a_time - times[0]).total_seconds()
            idx = int(offset // bucket_seconds)
            buckets[idx] = buckets.get(idx, 0) + 1

        if not buckets:
            return
        max_count = max(buckets.values())

        for idx, count in buckets.items():
            alpha = min(0.35, 0.08 * count)
            left = times[0] + timedelta(seconds=idx * bucket_seconds)
            right = times[0] + timedelta(seconds=(idx + 1) * bucket_seconds)
            self.timeline_ax.axvspan(left, right, alpha=alpha, color="red", zorder=0)

    def _on_timeline_click(self, event):
        """When user clicks on the timeline, show a time-travel snapshot of system state."""
        if event.inaxes != self.timeline_ax:
            return
        try:
            click_time = mdates.num2date(event.xdata).replace(tzinfo=None)
        except Exception:
            return

        # Find nearest anomaly marker if close
        best_marker = None
        best_dist = float("inf")
        for m in self._anomaly_marker_map:
            dist = abs((m["time"] - click_time).total_seconds())
            if dist < best_dist:
                best_dist = dist
                best_marker = m

        # Time-travel: reconstruct system state at clicked time
        self._show_time_travel(click_time)

        # If near an anomaly marker, also select it in Insights
        if best_marker and best_dist < 60:
            self.tab_widget.setCurrentIndex(2)
            self._select_anomaly_in_list(best_marker["anomaly"])

    def _show_time_travel(self, target_time: datetime):
        """Show a dialog with the full system state at the given point in time."""
        if not self.database_manager:
            return

        # Find the closest metrics row to target_time
        try:
            ts_str = target_time.isoformat()
            metrics = self.database_manager.get_metrics_by_timestamp(ts_str)
        except Exception:
            metrics = None

        if not metrics:
            # Fallback: query nearby rows
            try:
                rows = self.database_manager.get_recent_metrics(limit=5000)
                best = None
                best_d = float("inf")
                for r in rows:
                    try:
                        dt = datetime.fromisoformat(r["timestamp"])
                        d = abs((dt - target_time).total_seconds())
                        if d < best_d:
                            best_d = d
                            best = r
                    except Exception:
                        continue
                if best and best_d < 30:
                    metrics = best
            except Exception:
                pass

        if not metrics:
            QToolTip.showText(
                self.timeline_canvas.mapToGlobal(
                    self.timeline_canvas.rect().center()
                ),
                f"No data available near {target_time.strftime('%H:%M:%S')}",
            )
            return

        # Build snapshot text
        ts_display = target_time.strftime("%d %b %Y — %H:%M:%S")
        cpu = metrics.get("cpu_percent", 0)
        ram = metrics.get("ram_percent", 0)
        disk = metrics.get("disk_percent", 0)
        gpu = metrics.get("gpu_percent")
        procs = metrics.get("process_count", 0)
        top_proc = metrics.get("top_process_name", "N/A")
        top_mem = metrics.get("top_process_memory_mb")

        lines = [
            f"⏱ Time-Travel Snapshot: {ts_display}",
            f"",
            f"CPU:       {cpu:.1f}%",
            f"RAM:       {ram:.1f}%",
            f"Disk:      {disk:.1f}%",
            f"GPU:       {gpu:.1f}%" if gpu is not None else "GPU:       N/A",
            f"Processes: {procs}",
            f"Top:       {top_proc}" + (f" ({top_mem:.0f} MB)" if top_mem else ""),
        ]

        # Check if there was an anomaly at this time
        try:
            nearby_start = (target_time - timedelta(seconds=10)).isoformat()
            nearby_end = (target_time + timedelta(seconds=10)).isoformat()
            nearby_anomalies = self.database_manager.get_anomalies_in_range(
                nearby_start, nearby_end
            )
            if nearby_anomalies:
                a = nearby_anomalies[0]
                lines.append("")
                lines.append(f"⚠ Anomaly: {a.get('severity', '?')} "
                           f"(score {a.get('anomaly_score', 0):.3f})")
                desc = a.get("description", "")
                if desc:
                    lines.append(f"  {desc[:100]}")
        except Exception:
            pass

        QMessageBox.information(self, "Time-Travel Snapshot", "\n".join(lines))

    def _select_anomaly_in_list(self, anomaly: Dict):
        """Find and select the anomaly in the Insights list widget."""
        ts = anomaly.get("timestamp", "")
        for i in range(self.anomaly_list.count()):
            item = self.anomaly_list.item(i)
            data = item.data(Qt.UserRole)
            if data and data.get("timestamp") == ts:
                self.anomaly_list.setCurrentItem(item)
                self.on_anomaly_selected(item)
                return

    # ==================================================================
    # Insights
    # ==================================================================

    def create_insights_tab(self):
        insights_widget = QWidget()
        main_layout = QVBoxLayout()

        splitter = QSplitter(Qt.Horizontal)

        # Left: incident summary + anomaly list
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.incident_summary_label = QLabel("")
        self.incident_summary_label.setWordWrap(True)
        self.incident_summary_label.setStyleSheet(
            "padding: 6px; background: #ffeaa7; border-radius: 4px; font-size: 9pt;"
        )
        self.incident_summary_label.setVisible(False)
        left_layout.addWidget(self.incident_summary_label)

        self.anomaly_list = QListWidget()
        self.anomaly_list.setMinimumWidth(300)
        left_layout.addWidget(self.anomaly_list)

        left_panel.setLayout(left_layout)
        splitter.addWidget(left_panel)

        # Right: detail panel in a scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        detail_widget = QWidget()
        detail_layout = QVBoxLayout()
        detail_layout.setAlignment(Qt.AlignTop)

        self.detail_timestamp = QLabel("Timestamp: N/A")
        self.detail_severity = QLabel("Severity: N/A")
        self.detail_score = QLabel("Anomaly Score: N/A")
        self.detail_cpu = QLabel("CPU: N/A")
        self.detail_ram = QLabel("RAM: N/A")
        self.detail_disk = QLabel("Disk: N/A")
        self.detail_gpu = QLabel("GPU: N/A")
        self.detail_process_count = QLabel("Process Count: N/A")
        self.detail_top_process = QLabel("Top Process: N/A")

        # Executive summary
        self.detail_description = QLabel("")
        self.detail_description.setWordWrap(True)
        desc_font = QFont(); desc_font.setItalic(True)
        self.detail_description.setFont(desc_font)
        self.detail_description.setStyleSheet("color: #2d3436; padding: 4px; background: #f5f6fa; border-radius: 4px;")

        # Root-cause contributors
        self.detail_rootcause_header = QLabel("Root-Cause Contributors:")
        rc_font = QFont(); rc_font.setBold(True)
        self.detail_rootcause_header.setFont(rc_font)
        self.detail_rootcause = QLabel("")
        self.detail_rootcause.setWordWrap(True)
        # Use monospace for aligned contributor bars
        rc_detail_font = QFont("Consolas", 9)
        self.detail_rootcause.setFont(rc_detail_font)

        # Predictive forecasts
        self.detail_forecast_header = QLabel("Predictive Forecasts:")
        self.detail_forecast_header.setFont(rc_font)
        self.detail_forecast = QLabel("")
        self.detail_forecast.setWordWrap(True)

        # Process anomalies
        self.detail_proc_header = QLabel("Process Anomalies:")
        self.detail_proc_header.setFont(rc_font)
        self.detail_proc_anomalies = QLabel("")
        self.detail_proc_anomalies.setWordWrap(True)

        # Suggested actions
        self.detail_actions_header = QLabel("Suggested Actions:")
        self.detail_actions_header.setFont(rc_font)
        self.detail_suggested = QLabel("")
        self.detail_suggested.setWordWrap(True)

        for w in (
            self.detail_timestamp, self.detail_severity, self.detail_score,
            self.detail_description,
            self.detail_cpu, self.detail_ram, self.detail_disk, self.detail_gpu,
            self.detail_process_count, self.detail_top_process,
            self.detail_rootcause_header, self.detail_rootcause,
            self.detail_forecast_header, self.detail_forecast,
            self.detail_proc_header, self.detail_proc_anomalies,
            self.detail_actions_header, self.detail_suggested,
        ):
            w.setWordWrap(True)
            detail_layout.addWidget(w)

        detail_widget.setLayout(detail_layout)
        scroll.setWidget(detail_widget)
        splitter.addWidget(scroll)

        main_layout.addWidget(splitter)
        insights_widget.setLayout(main_layout)
        self.tab_widget.addTab(insights_widget, "Insights")

        self.anomaly_list.itemClicked.connect(self.on_anomaly_selected)
        self.refresh_anomaly_list()

    def refresh_anomaly_list(self):
        self.anomaly_list.clear()
        if not self.database_manager:
            return
        try:
            anomalies = self.database_manager.get_recent_anomalies(limit=200)
        except Exception:
            anomalies = []

        # Incident correlation
        try:
            from analysis.incident_correlator import correlate_incidents
            incidents = correlate_incidents(anomalies, gap_seconds=120)
            multi = [inc for inc in incidents if inc["count"] > 1]
            if multi:
                lines = [f"🔗 {len(multi)} incident(s) detected:"]
                for inc in multi[:5]:
                    lines.append(f"  • {inc['summary']}")
                self.incident_summary_label.setText("\n".join(lines))
                self.incident_summary_label.setVisible(True)
            else:
                self.incident_summary_label.setVisible(False)
        except Exception:
            self.incident_summary_label.setVisible(False)

        for a in anomalies:
            ts = a.get("timestamp", "N/A")
            sev = a.get("severity", "N/A")
            score = a.get("anomaly_score")
            try:
                dt = datetime.fromisoformat(ts)
                ts_display = dt.strftime("%d %b %Y \u2014 %H:%M:%S")
            except Exception:
                ts_display = ts
            score_str = f" [{score:.2f}]" if score is not None else ""
            display = f"{ts_display}   {sev}{score_str}"
            item = QListWidgetItem(display)
            color_map = {"High": QColor("red"), "Medium": QColor("orange"), "Low": QColor("goldenrod")}
            fg = color_map.get(sev)
            if fg:
                item.setForeground(fg)
            item.setData(Qt.UserRole, a)
            self.anomaly_list.addItem(item)

    def on_tab_changed(self, index: int):
        try:
            if self.tab_widget.tabText(index) == "Insights":
                self.refresh_anomaly_list()
        except Exception:
            pass

    def on_anomaly_selected(self, item: QListWidgetItem):
        a = item.data(Qt.UserRole) if item else None
        if not a:
            return

        ts = a.get("timestamp")
        sev = a.get("severity")
        score = a.get("anomaly_score")
        desc = a.get("description", "")

        try:
            dt = datetime.fromisoformat(ts)
            ts_display = dt.strftime("%d %b %Y — %H:%M:%S")
        except Exception:
            ts_display = ts

        metrics = None
        try:
            if self.database_manager:
                metrics = self.database_manager.get_metrics_by_timestamp(ts)
        except Exception:
            metrics = None

        self.detail_timestamp.setText(f"Timestamp: {ts_display}")
        self.detail_severity.setText(f"Severity: {sev}")
        self.detail_score.setText(
            f"Anomaly Score: {score:.4f}" if score is not None else "Anomaly Score: N/A"
        )

        if metrics:
            self.detail_cpu.setText(f"CPU: {metrics.get('cpu_percent', 'N/A'):.1f}%")
            self.detail_ram.setText(f"RAM: {metrics.get('ram_percent', 'N/A'):.1f}%")
            disk = metrics.get("disk_percent")
            self.detail_disk.setText(f"Disk: {disk:.1f}%" if disk is not None else "Disk: N/A")
            gpu = metrics.get("gpu_percent")
            self.detail_gpu.setText(f"GPU: {gpu:.1f}%" if gpu is not None else "GPU: N/A")
            self.detail_process_count.setText(f"Process Count: {metrics.get('process_count', 'N/A')}")
            top = metrics.get("top_process_name")
            top_mem = metrics.get("top_process_memory_mb")
            if top:
                mem_str = f" ({top_mem:.1f} MB)" if top_mem is not None else ""
                self.detail_top_process.setText(f"Top Process: {top}{mem_str}")
            else:
                self.detail_top_process.setText("Top Process: N/A")
        else:
            for lbl, default in [
                (self.detail_cpu, "CPU: N/A"), (self.detail_ram, "RAM: N/A"),
                (self.detail_disk, "Disk: N/A"), (self.detail_gpu, "GPU: N/A"),
                (self.detail_process_count, "Process Count: N/A"),
                (self.detail_top_process, "Top Process: N/A"),
            ]:
                lbl.setText(default)

        # Executive summary — 2-3 line brief of what happened
        self._populate_summary(metrics, sev, desc)

        # Root-cause analysis
        self._populate_root_cause(metrics)

        # Predictive forecasts
        self._populate_forecasts()

        # Process anomalies
        self._populate_process_anomalies()

    def _populate_summary(self, metrics: Optional[Dict], severity: str, description: str):
        """Generate a brief 2-3 line executive summary of the anomaly."""
        if not metrics:
            self.detail_description.setText("Anomaly detected but metrics unavailable for this timestamp.")
            return

        parts = []
        cpu = metrics.get("cpu_percent", 0)
        ram = metrics.get("ram_percent", 0)
        disk = metrics.get("disk_percent", 0)
        gpu = metrics.get("gpu_percent")

        if cpu > 90:
            parts.append(f"CPU at {cpu:.0f}% (critical)")
        elif cpu > 75:
            parts.append(f"CPU elevated at {cpu:.0f}%")

        if ram > 90:
            parts.append(f"RAM at {ram:.0f}% (critical)")
        elif ram > 80:
            parts.append(f"RAM elevated at {ram:.0f}%")

        if disk > 90:
            parts.append(f"Disk at {disk:.0f}% (near full)")

        if gpu is not None and gpu > 90:
            parts.append(f"GPU at {gpu:.0f}% (heavy load)")

        if parts:
            summary = f"{severity} severity anomaly: " + "; ".join(parts) + "."
        elif description:
            summary = f"{severity} severity: {description[:120]}"
        else:
            summary = f"{severity} severity anomaly detected — composite score elevated above threshold."

        self.detail_description.setText(summary)

    def _populate_root_cause(self, metrics: Optional[Dict]):
        if not metrics or not self.database_manager:
            self.detail_rootcause.setText("Insufficient data.")
            self.detail_suggested.setText("")
            return
        try:
            from analysis.root_cause import RootCauseAnalyzer
            analyzer = RootCauseAnalyzer()
            rows = self.database_manager.get_recent_metrics(limit=500)
            analyzer.compute_baseline(rows)
            z_list = analyzer.analyze_event(metrics)
            result = analyzer.interpret(z_list)

            # Format contributors with z-scores AND contribution percentages
            contributors = result.get("contributors", [])
            rc_lines = []
            for c in contributors:
                z = c.get("z", 0)
                pct = c.get("contribution_pct", 0)
                metric = c.get("metric", "?")
                level = c.get("level", "")
                bar_len = int(min(20, pct / 5))  # visual bar
                bar = "█" * bar_len + "░" * (20 - bar_len)
                rc_lines.append(
                    f"  {metric:<18s}  z={z:+.2f}  ({pct:.0f}%)  {bar}  [{level}]"
                )
            if rc_lines:
                self.detail_rootcause.setText("Contributors (ranked):\n" + "\n".join(rc_lines))
            else:
                self.detail_rootcause.setText("No significant contributors found.")

            # Actionable suggested actions
            actions = result.get("actions", [])
            action_lines = []
            for a in actions:
                action_lines.append(f"  ▸ {a}")
            self.detail_suggested.setText("\n".join(action_lines) if action_lines else "No action required.")
        except Exception as exc:
            self.detail_rootcause.setText(f"Error: {exc}")
            self.detail_suggested.setText("")

    def _populate_forecasts(self):
        if not self.database_manager:
            self.detail_forecast.setText("N/A")
            return
        try:
            from analysis.predictive import estimate_time_to_threshold, detect_memory_leak
            disk_info = estimate_time_to_threshold(self.database_manager)
            lines = []
            h = disk_info.get("hours_until_threshold")
            if h is not None:
                lines.append(f"Disk: ~{h:.1f} hours to {disk_info.get('current', '?')}% \u2192 95%  "
                             f"(R\u00b2={disk_info.get('r_squared', 0):.2f})")
            else:
                lines.append("Disk: no upward trend detected.")

            # Memory-leak check
            rows = self.database_manager.get_recent_metrics(limit=600)
            ram_series = [r.get("ram_percent") or 0 for r in rows]
            mem_info = detect_memory_leak(ram_series)
            if mem_info.get("leak_detected"):
                est = mem_info.get("estimated_hours_to_critical")
                lines.append(
                    f"Memory leak suspected (slope={mem_info.get('avg_slope', 0):.4f}/sample). "
                    + (f"~{est:.1f}h to critical." if est else "")
                )
            else:
                lines.append("Memory: no leak pattern detected.")

            self.detail_forecast.setText("\n".join(lines))
        except Exception as exc:
            self.detail_forecast.setText(f"Error: {exc}")

    def _populate_process_anomalies(self):
        if not self.database_manager:
            self.detail_proc_anomalies.setText("N/A")
            return
        try:
            from analysis.process_baseline import get_process_anomalies
            procs = get_process_anomalies(self.database_manager)
            if procs:
                lines = [
                    f"\u2022 {p['name']}: {p['memory_mb']:.0f} MB "
                    f"(baseline {p['baseline_memory_mb']:.0f} MB, "
                    f"+{p['deviation_sigma']:.1f}\u03c3)"
                    for p in procs[:5]
                ]
                self.detail_proc_anomalies.setText("\n".join(lines))
            else:
                self.detail_proc_anomalies.setText("No process anomalies.")
        except Exception as exc:
            self.detail_proc_anomalies.setText(f"Error: {exc}")
