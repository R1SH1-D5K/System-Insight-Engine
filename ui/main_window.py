"""Main window: tabs, menu, tray icon, status bar and refresh timer."""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime
from pathlib import Path

import psutil
from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QActionGroup, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QDialog, QLabel, QMainWindow, QMenu, QMessageBox,
    QSystemTrayIcon, QTabWidget, QToolButton,
)

import config
from ui import dialogs
from ui.dashboard import DashboardTab
from ui.insights import InsightsTab
from ui.theme import Theme, apply_theme, colors, current_theme, resolve_theme
from ui.timeline import TimelineTab
from ui.widgets import health_color, status_icon

logger = logging.getLogger("system_insight_engine")

_STATUS_RANK = {"Stable": 0, "Elevated": 1, "Critical": 2}


class _Bridge(QObject):
    """Carries results from worker threads to the UI thread."""

    report_done = Signal(str)
    report_failed = Signal(str)
    alert = Signal(dict)


class MainWindow(QMainWindow):
    def __init__(self, engine) -> None:
        super().__init__()
        self._engine = engine
        self._db = engine.db
        self._process = psutil.Process(os.getpid())
        self._process.cpu_percent(interval=None)
        self._shown_status = None
        self._shown_icon = None

        apply_theme(QApplication.instance(), self._configured_theme())
        self.setWindowTitle("System Insight Engine")
        self.resize(1280, 820)
        self.setMinimumSize(980, 640)

        self._bridge = _Bridge()
        self._bridge.report_done.connect(self._on_report_done)
        self._bridge.report_failed.connect(self._on_report_failed)
        self._bridge.alert.connect(self._on_alert)
        engine.alerts.set_desktop_callback(self._bridge.alert.emit)

        self.dashboard = DashboardTab(engine)
        self.timeline = TimelineTab(engine)
        self.insights = InsightsTab(engine)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.dashboard, "Dashboard")
        self.tabs.addTab(self.timeline, "Timeline")
        self.tabs.addTab(self.insights, "Insights")
        self.setCentralWidget(self.tabs)
        self.dashboard.report_requested.connect(self.generate_report)
        self.dashboard.export_requested.connect(self.export_data)
        self.dashboard.health_clicked.connect(self._show_health)
        self.dashboard.anomaly_activated.connect(self.open_anomaly)
        self.timeline.anomaly_activated.connect(self.open_anomaly)

        self._build_menu()
        self._build_shortcuts()
        self._monitoring = QLabel()
        self._usage = QLabel()
        self.statusBar().addWidget(self._monitoring)
        self.statusBar().addPermanentWidget(self._usage)
        self._tray = self._build_tray()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(2000)
        self.refresh()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_menu(self) -> None:
        menu = QMenu(self)
        themes = menu.addMenu("Theme")
        group = QActionGroup(self)
        self._theme_actions = {}
        for theme, text in ((Theme.DARK, "Dark"), (Theme.LIGHT, "Light"),
                            (Theme.SYSTEM, "Same as system")):
            action = themes.addAction(text)
            action.setCheckable(True)
            action.setChecked(theme is current_theme())
            action.triggered.connect(lambda _=False, t=theme: self.set_theme(t))
            group.addAction(action)
            self._theme_actions[theme] = action
        menu.addSeparator()
        menu.addAction("Settings…\tCtrl+,", self.show_settings)
        menu.addAction("Generate report\tCtrl+R", self.generate_report)
        menu.addAction("Export data…\tCtrl+E", self.export_data)
        menu.addSeparator()
        menu.addAction("Keyboard shortcuts\tF1", lambda: dialogs.show_shortcuts(self))
        menu.addAction("About", lambda: dialogs.show_about(self))
        menu.addSeparator()
        menu.addAction("Quit", QApplication.quit)
        button = QToolButton()
        button.setText("☰")
        button.setToolTip("Menu")
        button.setAccessibleName("Menu")
        button.setFixedSize(38, 34)
        button.setPopupMode(QToolButton.InstantPopup)
        button.setMenu(menu)
        self.tabs.setCornerWidget(button, Qt.TopRightCorner)

    def _build_shortcuts(self) -> None:
        for keys, slot in (
            ("Ctrl+1", lambda: self.tabs.setCurrentIndex(0)),
            ("Ctrl+2", lambda: self.tabs.setCurrentIndex(1)),
            ("Ctrl+3", lambda: self.tabs.setCurrentIndex(2)),
            ("Ctrl+R", self.generate_report),
            ("Ctrl+E", self.export_data),
            ("Ctrl+T", self.toggle_theme),
            ("Ctrl+,", self.show_settings),
            ("F5", self._force_refresh),
            ("F1", lambda: dialogs.show_shortcuts(self)),
        ):
            QShortcut(QKeySequence(keys), self, slot)

    def _build_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return None
        tray = QSystemTrayIcon(self)
        menu = QMenu(self)
        menu.addAction("Show window", self._show_window)
        menu.addAction("Quit", QApplication.quit)
        tray.setContextMenu(menu)
        tray.activated.connect(lambda reason: self._show_window()
                               if reason == QSystemTrayIcon.DoubleClick else None)
        tray.messageClicked.connect(self._show_window)
        return tray

    def _show_window(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------------
    # Refresh
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        if self.dashboard.isVisible():
            self.dashboard.refresh()
        self.timeline.refresh()
        self.insights.refresh()
        self._refresh_status_bar()
        self._refresh_health(self._engine.snapshot().get("health"))

    def _force_refresh(self) -> None:
        self.timeline.refresh(force=True)
        self.refresh()

    def _refresh_status_bar(self) -> None:
        snap = self._engine.snapshot()
        palette = colors()
        if not snap:
            color, text = palette["yellow"], "Starting"
        elif self._engine.is_collecting:
            when = datetime.fromisoformat(snap["timestamp"])
            color = palette["green"]
            text = (f"Monitoring every {config.SAMPLING_INTERVAL_SECONDS} s"
                    f"  ·  last sample {when:%H:%M:%S}")
        else:
            color, text = palette["red"], "Monitoring has stopped; see the log file"
        self._monitoring.setText(
            f"<span style='color:{color}'>●</span>&nbsp; {text}")
        cpu = self._process.cpu_percent(interval=None) / (psutil.cpu_count() or 1)
        memory = self._process.memory_info().rss / 1024 ** 2
        self._usage.setText(f"This app: {cpu:.1f}% CPU, {memory:.0f} MB")

    def _refresh_health(self, health) -> None:
        if not health:
            return
        color = health_color(health["health_score"])
        if color != self._shown_icon:
            self._shown_icon = color
            icon = status_icon(color)
            self.setWindowIcon(icon)
            if self._tray:
                self._tray.setIcon(icon)
                self._tray.show()
        if self._tray:
            self._tray.setToolTip(
                f"System health {health['health_score']:.0f}: {health['reason']}")
        status = health["status"]
        if (status == "Critical" and self._shown_status is not None
                and _STATUS_RANK[status] > _STATUS_RANK[self._shown_status]
                and config.ENABLE_ANOMALY_NOTIFICATIONS):
            self._notify("System health is critical", health["reason"], "High")
        self._shown_status = status

    # ------------------------------------------------------------------
    # Notifications
    # ------------------------------------------------------------------

    def _on_alert(self, payload: dict) -> None:
        self._notify(f"{payload['severity']} severity anomaly",
                     payload["description"], payload["severity"])

    def _notify(self, title: str, message: str, severity: str) -> None:
        if self._tray:
            icon = QSystemTrayIcon.Critical if severity == "High" else QSystemTrayIcon.Warning
            self._tray.showMessage(title, message, icon, 6000)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def open_anomaly(self, anomaly_id: int) -> None:
        self.tabs.setCurrentWidget(self.insights)
        self.insights.select_anomaly(anomaly_id)

    @staticmethod
    def _configured_theme() -> Theme:
        try:
            return Theme(config.UI_DEFAULT_THEME)
        except ValueError:
            return Theme.DARK

    def toggle_theme(self) -> None:
        dark = resolve_theme(current_theme()) is Theme.DARK
        self.set_theme(Theme.LIGHT if dark else Theme.DARK)

    def set_theme(self, theme: Theme) -> None:
        config.update_settings({"UI_DEFAULT_THEME": theme.value}, self._db)
        self._apply_theme()

    def _apply_theme(self) -> None:
        apply_theme(QApplication.instance(), self._configured_theme())
        self._theme_actions[current_theme()].setChecked(True)
        for tab in (self.dashboard, self.timeline, self.insights):
            tab.apply_theme()
        self.refresh()

    def show_settings(self) -> None:
        dialog = dialogs.SettingsDialog(self)
        if dialog.exec() == QDialog.Accepted:
            self.apply_settings(dialog.values())

    def apply_settings(self, values: dict) -> None:
        config.update_settings(values, self._db)
        self._engine.settings_changed()
        self.timeline.apply_settings()
        self._apply_theme()
        logger.info("Settings saved.")

    def export_data(self) -> None:
        dialogs.run_export(self._db, self)

    def _show_health(self) -> None:
        health = self._engine.snapshot().get("health")
        if health:
            dialogs.show_health(self, health)

    def generate_report(self) -> None:
        button = self.dashboard.report_button
        if not button.isEnabled():
            return  # one is already being made
        button.setEnabled(False)
        button.setText("Generating…")
        health = self._engine.snapshot().get("health")
        threading.Thread(target=self._report_worker, args=(health,), daemon=True).start()

    def _report_worker(self, health) -> None:
        try:
            from reports.report_generator import DiagnosticReport
            path = DiagnosticReport(self._db).generate(health_info=health)
        except Exception as exc:
            logger.exception("Report failed")
            self._bridge.report_failed.emit(str(exc))
        else:
            self._bridge.report_done.emit(str(path))

    def _reset_report_button(self) -> None:
        self.dashboard.report_button.setEnabled(True)
        self.dashboard.report_button.setText("Generate report")

    def _on_report_done(self, path: str) -> None:
        self._reset_report_button()
        box = QMessageBox(self)
        box.setWindowTitle("Report ready")
        box.setText(f"Saved as {Path(path).name}")
        show = box.addButton("Open report", QMessageBox.AcceptRole)
        folder = box.addButton("Show folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is show:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        elif box.clickedButton() is folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))

    def _on_report_failed(self, message: str) -> None:
        self._reset_report_button()
        QMessageBox.warning(self, "Report", f"The report could not be created:\n{message}")


__all__ = ["MainWindow"]
