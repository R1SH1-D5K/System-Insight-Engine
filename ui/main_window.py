"""
Main Window — PySide6 UI for System Insight Engine.

Tabs:
  1. Dashboard  – metric cards with sparklines, circular health gauge, summary, actions.
  2. Timeline   – pyqtgraph real-time chart with crosshair hover & anomaly markers.
  3. Insights   – anomaly list with custom delegate, root-cause bars, forecasts, actions.

Theme: Dark / Light toggle via ui.theme module.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import threading
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np
import psutil

from PySide6.QtWidgets import (
    QMainWindow, QTabWidget, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QGridLayout, QFrame, QListWidget, QListWidgetItem, QSplitter,
    QPushButton, QComboBox, QMessageBox, QScrollArea,
    QStatusBar, QFileDialog, QApplication,
    QSystemTrayIcon, QMenu, QGraphicsDropShadowEffect,
    QStyledItemDelegate, QStyleOptionViewItem, QStyle,
    QSizePolicy, QToolButton,
)
from PySide6.QtCore import (
    Qt, QTimer, Signal, QObject, QRectF, QPropertyAnimation,
    QEasingCurve, Property, QSize,
)
from PySide6.QtGui import (
    QFont, QColor, QPainter, QPen, QBrush,
    QKeySequence, QIcon, QPixmap, QShortcut,
    QLinearGradient, QPainterPath, QFontDatabase,
)

import pyqtgraph as pg

from ui.theme import Theme, apply_theme, get_palette, resolve_theme

from config import UI_THRESHOLD_CRITICAL, UI_THRESHOLD_WARNING

if TYPE_CHECKING:
    from database.db_manager import DatabaseManager

logger = logging.getLogger("system_insight_engine")

# Current theme state (module level so all widgets can query it)
_current_theme: Theme = Theme.DARK


def _ui_font(size: int, bold: bool = False) -> QFont:
    """Return app-consistent UI font with requested size/weight."""
    app = QApplication.instance()
    base_font = app.font() if app else QFont()
    font = QFont(base_font)
    font.setPointSize(size)
    font.setBold(bold)
    return font


def _mono_font(size: int) -> QFont:
    """Return a readable monospace font with fallback."""
    preferred = ["JetBrains Mono", "Cascadia Mono", "Consolas"]
    available = set(QFontDatabase.families())
    family = next((name for name in preferred if name in available), "Consolas")
    return QFont(family, size)


def _shadow(blur: int = 20, dx: int = 0, dy: int = 4, alpha: int = 60) -> QGraphicsDropShadowEffect:
    """Create a drop shadow effect."""
    s = QGraphicsDropShadowEffect()
    s.setBlurRadius(blur)
    s.setOffset(dx, dy)
    s.setColor(QColor(0, 0, 0, alpha))
    return s


# ── Helper signal bridge (thread → UI) ──────────────────────────────────

class _SignalBridge(QObject):
    report_done = Signal(str)
    report_error = Signal(str)
    health_ready = Signal(dict)


# ── Sparkline widget ─────────────────────────────────────────────────────

class _Sparkline(QWidget):
    """Tiny QPainter line chart showing the last N values."""

    def __init__(self, color: str = "#60a5fa", max_points: int = 30, parent=None):
        super().__init__(parent)
        self._color = color
        self._data: deque = deque(maxlen=max_points)
        self.setFixedHeight(32)
        self.setMinimumWidth(80)

    def add_value(self, v: float):
        self._data.append(v)
        self.update()

    def paintEvent(self, event):
        if len(self._data) < 2:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()
        data = list(self._data)
        lo = min(data)
        hi = max(data)
        rng = hi - lo if hi != lo else 1.0

        # Build path
        path = QPainterPath()
        n = len(data)
        for i, v in enumerate(data):
            x = i / (n - 1) * w
            y = h - ((v - lo) / rng) * (h - 4) - 2
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)

        # Gradient fill under the line
        fill_path = QPainterPath(path)
        fill_path.lineTo(w, h)
        fill_path.lineTo(0, h)
        fill_path.closeSubpath()

        grad = QLinearGradient(0, 0, 0, h)
        c = QColor(self._color)
        c.setAlpha(40)
        grad.setColorAt(0, c)
        c.setAlpha(0)
        grad.setColorAt(1, c)
        painter.fillPath(fill_path, QBrush(grad))

        # Draw line
        pen = QPen(QColor(self._color), 2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.drawPath(path)

        painter.end()


# ── Circular health gauge widget ─────────────────────────────────────────

class _HealthGauge(QWidget):
    """Custom circular gauge that paints a 0-100 health score as an animated ring."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._score: float = 100.0
        self._display_score: float = 100.0  # for animation
        self._status: str = "Stable"
        self.setFixedSize(180, 180)

        # Animation for smooth score transitions
        self._anim = QPropertyAnimation(self, b"display_score")
        self._anim.setDuration(600)
        self._anim.setEasingCurve(QEasingCurve.InOutCubic)

    def _get_display_score(self) -> float:
        return self._display_score

    def _set_display_score(self, val: float):
        self._display_score = val
        self.update()

    display_score = Property(float, _get_display_score, _set_display_score)

    def set_score(self, score: float, status: str = ""):
        score = max(0.0, min(100.0, score))
        if status:
            self._status = status

        # Animate from current display value to new score
        self._anim.stop()
        self._anim.setStartValue(self._display_score)
        self._anim.setEndValue(score)
        self._anim.start()
        self._score = score

    def _score_color(self, score: float) -> QColor:
        p = get_palette(_current_theme)
        if score >= 70:
            return QColor(p["green"])
        elif score >= 40:
            return QColor(p["yellow"])
        else:
            return QColor(p["red"])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        p = get_palette(_current_theme)
        size = min(self.width(), self.height())
        margin = 14
        rect = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)

        # Background ring (track)
        track_color = QColor(p["border"])
        pen = QPen(track_color, 12)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawArc(rect, 0, 360 * 16)

        # Colored arc
        color = self._score_color(self._display_score)
        pen = QPen(color, 12)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        span = int(self._display_score / 100.0 * 360 * 16)
        painter.drawArc(rect, 90 * 16, -span)

        # Center score text
        painter.setPen(QPen(color))
        font = _ui_font(28, bold=True)
        painter.setFont(font)
        painter.drawText(rect, Qt.AlignCenter, f"{int(self._display_score)}")

        # Status label below score
        painter.setPen(QPen(QColor(p["text_dim"])))
        font = _ui_font(10)
        painter.setFont(font)
        status_rect = QRectF(rect.left(), rect.center().y() + 20, rect.width(), 30)
        painter.drawText(status_rect, Qt.AlignHCenter | Qt.AlignTop, self._status)
        painter.end()


# ── Metric card widget ───────────────────────────────────────────────────

class _MetricCard(QFrame):
    """Styled card with accent border, large value, sparkline, and trend arrow."""

    ACCENT_COLORS = {
        "CPU": "card_cpu",
        "RAM": "card_ram",
        "Disk": "card_disk",
        "GPU": "card_gpu",
    }

    ICONS = {
        "CPU": "\U0001f9e0",   # brain
        "RAM": "\U0001f4be",   # floppy / memory
        "Disk": "\U0001f4bf",  # disc
        "GPU": "\u26a1",       # lightning
    }

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title_text = title
        self._trend: str = ""  # up down stable
        self.setProperty("class", "card")
        self.setMinimumWidth(160)

        layout = QVBoxLayout()
        layout.setContentsMargins(14, 10, 14, 8)
        layout.setSpacing(2)

        icon = self.ICONS.get(title, "")
        self._title = QLabel(f"{icon}  {title}" if icon else title)
        self._title.setProperty("class", "title")
        self._title.setAlignment(Qt.AlignCenter)

        self._value = QLabel("--")
        self._value.setProperty("class", "value")
        self._value.setAlignment(Qt.AlignCenter)

        self._subtitle = QLabel("")
        self._subtitle.setProperty("class", "subtitle")
        self._subtitle.setAlignment(Qt.AlignCenter)

        # Trend arrow label
        self._trend_label = QLabel("")
        self._trend_label.setAlignment(Qt.AlignCenter)
        self._trend_label.setFixedHeight(16)

        # Sparkline
        accent_key = self.ACCENT_COLORS.get(title, "accent")
        p = get_palette(_current_theme)
        spark_color = p.get(accent_key, p["accent"])
        self._sparkline = _Sparkline(color=spark_color)

        layout.addWidget(self._title)
        layout.addWidget(self._value)
        layout.addWidget(self._trend_label)
        layout.addWidget(self._sparkline)
        layout.addWidget(self._subtitle)
        self.setLayout(layout)

        self.setGraphicsEffect(_shadow(blur=16, dy=3, alpha=40))

    def set_value(self, text: str, subtitle: str = ""):
        self._value.setText(text)
        if subtitle:
            self._subtitle.setText(subtitle)

    def set_color(self, color: str):
        self._value.setStyleSheet(f"color: {color}; font-size: 22pt; font-weight: bold;")

    def add_sparkline_value(self, v: float):
        self._sparkline.add_value(v)

    def set_trend(self, direction: str, delta: float):
        """Set trend arrow. direction: 'up', 'down', or 'stable'."""
        p = get_palette(_current_theme)
        if direction == "up":
            self._trend_label.setText(f"\u25b2 +{abs(delta):.1f}%")
            self._trend_label.setStyleSheet(f"color: {p['red']}; font-size: 8pt; font-weight: bold;")
        elif direction == "down":
            self._trend_label.setText(f"\u25bc -{abs(delta):.1f}%")
            self._trend_label.setStyleSheet(f"color: {p['green']}; font-size: 8pt; font-weight: bold;")
        else:
            self._trend_label.setText("\u25cf stable")
            self._trend_label.setStyleSheet(f"color: {p['text_muted']}; font-size: 8pt;")

    def update_sparkline_color(self):
        """Update sparkline color from current theme palette."""
        accent_key = self.ACCENT_COLORS.get(self._title_text, "accent")
        p = get_palette(_current_theme)
        self._sparkline._color = p.get(accent_key, p["accent"])

    def paintEvent(self, event):
        """Draw accent left border."""
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        p = get_palette(_current_theme)
        accent_key = self.ACCENT_COLORS.get(self._title_text, "accent")
        accent = p.get(accent_key, p["accent"])
        painter.setBrush(QBrush(QColor(accent)))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(0, 6, 4, self.height() - 12, 2, 2)
        painter.end()


# ── Custom anomaly list delegate ─────────────────────────────────────────

class _AnomalyDelegate(QStyledItemDelegate):
    """Rich rendering for anomaly list items: severity pill, score bar, formatted text."""

    def sizeHint(self, option, index):
        return QSize(option.rect.width(), 52)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index):
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)

        p = get_palette(_current_theme)
        rect = option.rect
        data = index.data(Qt.UserRole)

        # Background
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(rect, QColor(p["selection_bg"]))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(rect, QColor(p["bg_overlay"]))

        if not data:
            painter.restore()
            return

        ts = data.get("timestamp", "")
        sev = data.get("severity", "Low")
        score = data.get("anomaly_score", 0)

        try:
            dt = datetime.fromisoformat(ts)
            ts_display = dt.strftime("%H:%M:%S")
            date_display = dt.strftime("%d %b")
        except Exception:
            ts_display = ts[:8] if len(ts) >= 8 else ts
            date_display = ""

        x = rect.x() + 8
        y = rect.y()
        w = rect.width() - 16

        # Severity pill
        sev_colors = {"High": p["red"], "Medium": p["orange"], "Low": p["yellow"]}
        pill_color = QColor(sev_colors.get(sev, p["text_muted"]))
        painter.setBrush(QBrush(pill_color))
        painter.setPen(Qt.NoPen)
        pill_w = 52
        pill_h = 18
        pill_y = y + 8
        painter.drawRoundedRect(QRectF(x, pill_y, pill_w, pill_h), 9, 9)

        # Severity text
        painter.setPen(QPen(QColor("#ffffff")))
        pill_font = _ui_font(7, bold=True)
        painter.setFont(pill_font)
        painter.drawText(QRectF(x, pill_y, pill_w, pill_h), Qt.AlignCenter, sev)

        # Timestamp
        painter.setPen(QPen(QColor(p["text"])))
        ts_font = _ui_font(9, bold=True)
        painter.setFont(ts_font)
        painter.drawText(x + pill_w + 10, pill_y + 13, ts_display)

        # Date
        painter.setPen(QPen(QColor(p["text_muted"])))
        date_font = _ui_font(7)
        painter.setFont(date_font)
        painter.drawText(x + pill_w + 75, pill_y + 12, date_display)

        # Score bar
        bar_y = y + 32
        bar_h = 5
        bar_w = min(w - pill_w - 20, 120)
        bar_x = x + pill_w + 10

        # Track
        painter.setBrush(QBrush(QColor(p["bg_surface_2"])))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 2, 2)

        # Fill
        fill_w = max(2, score * bar_w)
        score_color = pill_color
        painter.setBrush(QBrush(score_color))
        painter.drawRoundedRect(QRectF(bar_x, bar_y, fill_w, bar_h), 2, 2)

        # Score text
        painter.setPen(QPen(QColor(p["text_dim"])))
        score_font = _ui_font(7)
        painter.setFont(score_font)
        painter.drawText(int(bar_x + bar_w + 6), int(bar_y + bar_h), f"{score:.2f}")

        # Duration / recurrence badges (right-aligned)
        duration = data.get("duration_s", 0)
        recurrence = data.get("recurrence_count", 0)
        badge_x = rect.right() - 10
        badge_font = _ui_font(7)
        painter.setFont(badge_font)

        if recurrence and recurrence > 0:
            badge_text = f"\u21bb{recurrence}"
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(badge_text) + 10
            badge_x -= tw
            painter.setPen(Qt.NoPen)
            rec_bg = QColor(p["orange"])
            rec_bg.setAlpha(50)
            painter.setBrush(QBrush(rec_bg))
            painter.drawRoundedRect(QRectF(badge_x, pill_y + 1, tw, 16), 7, 7)
            painter.setPen(QPen(QColor(p["orange"])))
            painter.drawText(QRectF(badge_x, pill_y + 1, tw, 16), Qt.AlignCenter, badge_text)
            badge_x -= 4

        if duration and duration > 0:
            if duration < 60:
                dur_text = f"{duration:.0f}s"
            else:
                dur_text = f"{duration / 60:.1f}m"
            dur_text = f"\u23f1{dur_text}"
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(dur_text) + 10
            badge_x -= tw
            painter.setPen(Qt.NoPen)
            dur_bg = QColor(p["accent"])
            dur_bg.setAlpha(40)
            painter.setBrush(QBrush(dur_bg))
            painter.drawRoundedRect(QRectF(badge_x, pill_y + 1, tw, 16), 7, 7)
            painter.setPen(QPen(QColor(p["accent"])))
            painter.drawText(QRectF(badge_x, pill_y + 1, tw, 16), Qt.AlignCenter, dur_text)

        painter.restore()


# ══════════════════════════════════════════════════════════════════════════
# Main Window
# ══════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self, database_manager: Optional["DatabaseManager"] = None):
        super().__init__()
        import config as cfg
        self.setWindowTitle("System Insight Engine")
        self.setGeometry(100, 100, 1200, 800)
        self.database_manager = database_manager

        # Internal state
        self._timeline_minutes: int = 60
        self._health_info: Dict = {}
        self._last_toast_status: str = "Stable"
        self._prev_metrics: Optional[Dict] = None  # for trend arrows
        self._ui_state = {
            "show_anomaly_markers": cfg.UI_SHOW_ANOMALY_MARKERS,
            "show_threshold_lines": cfg.UI_SHOW_THRESHOLD_LINES,
            "show_rolling_avg": cfg.UI_ROLLING_AVG_DEFAULT,
            "overlay_mode": False,
        }

        # Apply default theme (may be overridden by persisted settings)
        global _current_theme
        import config as _cfg_theme
        _theme_map = {"dark": Theme.DARK, "light": Theme.LIGHT, "system": Theme.SYSTEM}
        _current_theme = _theme_map.get(_cfg_theme.UI_DEFAULT_THEME, Theme.DARK)
        apply_theme(QApplication.instance(), _current_theme)

        # Signal bridge
        self._bridge = _SignalBridge()
        self._bridge.report_done.connect(self._on_report_done)
        self._bridge.report_error.connect(self._on_report_error)
        self._bridge.health_ready.connect(self._on_health_ready)

        # System tray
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
        self._status_monitor_label = QLabel("  ● Monitoring: Active")
        self._status_last_sample = QLabel("Last sample: --")
        self._status_sampling = QLabel(f"Sampling: {cfg.SAMPLING_INTERVAL_SECONDS}s")
        self._status_retention = QLabel(f"Retention: {cfg.RETENTION_DAYS}d")
        self._status_overhead = QLabel("Overhead: -- CPU, -- MB  ")

        self._status_bar.addWidget(self._status_monitor_label)
        self._status_bar.addWidget(QLabel("  │  "))
        self._status_bar.addWidget(self._status_last_sample)
        self._status_bar.addWidget(QLabel("  │  "))
        self._status_bar.addWidget(self._status_sampling)
        self._status_bar.addWidget(QLabel("  │  "))
        self._status_bar.addWidget(self._status_retention)
        self._status_bar.addPermanentWidget(self._status_overhead)

        # ── Gear menu (top-right application control) ────────────────────
        self._gear_btn = QToolButton()
        self._gear_btn.setText("⚙")
        self._gear_btn.setProperty("class", "secondary")
        self._gear_btn.setFixedSize(36, 36)
        self._gear_btn.setCursor(Qt.PointingHandCursor)
        self._gear_btn.setPopupMode(QToolButton.InstantPopup)
        self._gear_btn.setToolTip("Application Menu")

        gear_menu = QMenu(self)

        # Theme submenu
        theme_menu = gear_menu.addMenu("🎨  Theme")
        self._theme_actions = {}
        for tname, tlabel in [("dark", "☾  Dark"), ("light", "☀  Light"), ("system", "🖥  System Default")]:
            act = theme_menu.addAction(tlabel)
            act.setCheckable(True)
            act.triggered.connect(lambda checked, t=tname: self._set_theme(t))
            self._theme_actions[tname] = act
        # Mark current theme
        self._sync_theme_checks()

        gear_menu.addSeparator()
        gear_menu.addAction("⚙  Settings        Ctrl+,", self._show_settings_dialog)
        gear_menu.addAction("📄  Generate Report  Ctrl+R", self._generate_report)
        gear_menu.addAction("📤  Export Data      Ctrl+E", self._export_data)
        gear_menu.addSeparator()
        gear_menu.addAction("ℹ  About", self._show_about_dialog)
        gear_menu.addSeparator()
        gear_menu.addAction("✕  Exit", QApplication.quit)

        self._gear_btn.setMenu(gear_menu)

        # Place gear button in the tab widget's corner
        self.tab_widget.setCornerWidget(self._gear_btn, Qt.TopRightCorner)

        # Keyboard shortcuts
        QShortcut(QKeySequence("Ctrl+1"), self, lambda: self.tab_widget.setCurrentIndex(0))
        QShortcut(QKeySequence("Ctrl+2"), self, lambda: self.tab_widget.setCurrentIndex(1))
        QShortcut(QKeySequence("Ctrl+3"), self, lambda: self.tab_widget.setCurrentIndex(2))
        QShortcut(QKeySequence("Ctrl+R"), self, self._generate_report)
        QShortcut(QKeySequence("Ctrl+E"), self, self._export_data)
        QShortcut(QKeySequence("Ctrl+T"), self, self._toggle_theme)
        QShortcut(QKeySequence("F5"), self, self._force_refresh)
        QShortcut(QKeySequence("F1"), self, self._show_shortcuts_help)
        QShortcut(QKeySequence("Ctrl+,"), self, self._show_settings_dialog)

        # Timers
        self.dashboard_timer = QTimer(self)
        self.dashboard_timer.setInterval(5000)
        self.dashboard_timer.timeout.connect(self.refresh_dashboard)
        self.dashboard_timer.start()

        self.timeline_timer = QTimer(self)
        self.timeline_timer.setInterval(5000)
        self.timeline_timer.timeout.connect(self.update_timeline)
        self.timeline_timer.start()

        self.health_timer = QTimer(self)
        self.health_timer.setInterval(15000)
        self.health_timer.timeout.connect(self._compute_health_bg)
        self.health_timer.start()

        self._overhead_timer = QTimer(self)
        self._overhead_timer.setInterval(10000)
        self._overhead_timer.timeout.connect(self._update_overhead)
        self._overhead_timer.start()
        self._own_process = psutil.Process(os.getpid())

        # Initial refresh
        self.refresh_dashboard()
        self._compute_health_bg()
        self._update_overhead()
        QTimer.singleShot(0, self._apply_responsive_spacing)

    # ── Utility ──────────────────────────────────────────────────────────

    def _force_refresh(self):
        self.refresh_dashboard()
        self.update_timeline()
        self._compute_health_bg()
        self.refresh_anomaly_list()

    def _update_overhead(self):
        try:
            cpu = self._own_process.cpu_percent(interval=None)
            mem = self._own_process.memory_info().rss / (1024 * 1024)
            self._status_overhead.setText(f"Overhead: {cpu:.1f}% CPU, {mem:.0f} MB  ")
        except Exception:
            pass

    def _toggle_theme(self):
        """Quick toggle: Dark ↔ Light (keyboard shortcut Ctrl+T)."""
        global _current_theme
        resolved = resolve_theme(_current_theme)
        new = Theme.LIGHT if resolved == Theme.DARK else Theme.DARK
        self._set_theme(new.value)

    def _set_theme(self, name: str):
        """Set theme by name ('dark', 'light', 'system') and refresh UI."""
        global _current_theme
        _current_theme = {"dark": Theme.DARK, "light": Theme.LIGHT, "system": Theme.SYSTEM}.get(name, Theme.DARK)
        apply_theme(QApplication.instance(), _current_theme)
        self._sync_theme_checks()

        # Persist to DB
        if self.database_manager is not None:
            try:
                self.database_manager.set_setting("UI_DEFAULT_THEME", name)
            except Exception:
                pass

        # Update chart backgrounds
        if hasattr(self, "_chart_widget"):
            p = get_palette(_current_theme)
            self._chart_widget.setBackground(p["chart_bg"])
            for plot in self._timeline_plots:
                plot.getAxis("left").setPen(pg.mkPen(p["chart_grid"]))
                plot.getAxis("left").setTextPen(pg.mkPen(p["text_dim"]))
                plot.getAxis("bottom").setPen(pg.mkPen(p["chart_grid"]))
                plot.getAxis("bottom").setTextPen(pg.mkPen(p["text_dim"]))

        # Update sparkline colors
        for card in (self.cpu_card, self.ram_card, self.disk_card, self.gpu_card):
            card.update_sparkline_color()

        # Update tray icon
        if self._tray_icon is not None:
            p = get_palette(_current_theme)
            score = self._health_info.get("health_score", 100) if self._health_info else 100
            color = p["green"] if score >= 70 else (p["yellow"] if score >= 40 else p["red"])
            pix = QPixmap(64, 64)
            pix.fill(QColor(color))
            self._tray_icon.setIcon(QIcon(pix))

        # Force redraw
        self.update()
        self.refresh_dashboard()
        self.update_timeline()

        # Update severity legend chips and column header
        self._update_severity_chips()

    def _sync_theme_checks(self):
        """Keep theme submenu radio checks in sync."""
        current_name = _current_theme.value
        for tname, act in self._theme_actions.items():
            act.setChecked(tname == current_name)

    def _update_severity_chips(self):
        """Refresh severity legend chip colors and column header for current theme."""
        p = get_palette(_current_theme)
        sev_map = {"High": p["red"], "Medium": p["orange"], "Low": p["yellow"]}
        for chip_list in (
            getattr(self, "_dashboard_sev_chips", []),
            getattr(self, "_insights_sev_chips", []),
        ):
            for chip in chip_list:
                name = chip.property("sev_name")
                color = sev_map.get(name, p["text"])
                chip.setText(f"<span style='color:{color};'>\u25cf</span> {name}")
        if hasattr(self, "_activity_col_header"):
            self._activity_col_header.setStyleSheet(
                f"color: {p['text_muted']}; padding: 4px 0; "
                f"border-bottom: 1px solid {p['border']};"
            )

    def _show_shortcuts_help(self):
        """Show a keyboard shortcuts help overlay."""
        p = get_palette(_current_theme)
        shortcuts = [
            ("Ctrl+1", "Switch to Dashboard"),
            ("Ctrl+2", "Switch to Timeline"),
            ("Ctrl+3", "Switch to Insights"),
            ("Ctrl+R", "Generate Report"),
            ("Ctrl+E", "Export Data"),
            ("Ctrl+T", "Toggle Dark/Light Theme"),
            ("Ctrl+,", "Open Settings"),
            ("F5", "Force Refresh All"),
            ("F1", "Show This Help"),
        ]
        accent = p["accent"]
        rows = "".join(
            f"<tr><td style='padding:4px 16px 4px 8px; font-weight:bold; "
            f"color:{accent};'>{key}</td>"
            f"<td style='padding:4px 8px;'>{desc}</td></tr>"
            for key, desc in shortcuts
        )
        html = (
            f"<h2 style='color:{accent}'>Keyboard Shortcuts</h2>"
            f"<table style='font-size:11pt;'>{rows}</table>"
        )
        msg = QMessageBox(self)
        msg.setWindowTitle("Keyboard Shortcuts")
        msg.setTextFormat(Qt.RichText)
        msg.setText(html)
        msg.exec()

    def _show_settings_dialog(self):
        """Open a Settings dialog to configure runtime parameters."""
        import config as cfg
        from PySide6.QtWidgets import (
            QDialog, QDialogButtonBox, QSpinBox, QDoubleSpinBox,
            QFormLayout, QTabWidget, QGroupBox, QLineEdit, QCheckBox,
        )

        dlg = QDialog(self)
        dlg.setWindowTitle("Settings")
        dlg.setMinimumWidth(500)
        layout = QVBoxLayout()

        tabs = QTabWidget()

        # ── General tab ──
        gen_widget = QWidget()
        gen_form = QFormLayout()

        sampling_spin = QSpinBox()
        sampling_spin.setRange(1, 60)
        sampling_spin.setSuffix(" seconds")
        sampling_spin.setValue(cfg.SAMPLING_INTERVAL_SECONDS)
        gen_form.addRow("Collection Interval:", sampling_spin)

        retention_spin = QSpinBox()
        retention_spin.setRange(1, 365)
        retention_spin.setSuffix(" days")
        retention_spin.setValue(cfg.RETENTION_DAYS)
        gen_form.addRow("Data Retention:", retention_spin)

        cooldown_spin = QSpinBox()
        cooldown_spin.setRange(10, 3600)
        cooldown_spin.setSuffix(" seconds")
        cooldown_spin.setValue(cfg.ANOMALY_COOLDOWN_SECONDS)
        gen_form.addRow("Anomaly Cooldown:", cooldown_spin)

        gpu_cb = QCheckBox("Enable GPU monitoring (nvidia-smi)")
        gpu_cb.setChecked(cfg.ENABLE_GPU_MONITORING)
        gen_form.addRow(gpu_cb)

        notif_cb = QCheckBox("Show anomaly toast notifications")
        notif_cb.setChecked(cfg.ENABLE_ANOMALY_NOTIFICATIONS)
        gen_form.addRow(notif_cb)

        gen_widget.setLayout(gen_form)
        tabs.addTab(gen_widget, "General")

        # ── Detection tab ──
        det_widget = QWidget()
        det_form = QFormLayout()

        score_thresh = QDoubleSpinBox()
        score_thresh.setRange(0.05, 0.95)
        score_thresh.setSingleStep(0.05)
        score_thresh.setDecimals(2)
        score_thresh.setValue(cfg.ANOMALY_SCORE_THRESHOLD)
        det_form.addRow("Score Threshold:", score_thresh)

        sev_high = QDoubleSpinBox()
        sev_high.setRange(0.10, 1.0)
        sev_high.setSingleStep(0.01)
        sev_high.setDecimals(2)
        sev_high.setValue(cfg.SEVERITY_HIGH)
        det_form.addRow("Severity High (≥):", sev_high)

        sev_med = QDoubleSpinBox()
        sev_med.setRange(0.10, 1.0)
        sev_med.setSingleStep(0.01)
        sev_med.setDecimals(2)
        sev_med.setValue(cfg.SEVERITY_MEDIUM)
        det_form.addRow("Severity Medium (≥):", sev_med)

        contam = QDoubleSpinBox()
        contam.setRange(0.001, 0.20)
        contam.setSingleStep(0.005)
        contam.setDecimals(3)
        contam.setValue(cfg.ANOMALY_CONTAMINATION)
        det_form.addRow("IF Contamination:", contam)

        corr_cb = QCheckBox("Enable multi-metric correlation")
        corr_cb.setChecked(cfg.ENABLE_MULTI_METRIC_CORRELATION)
        det_form.addRow(corr_cb)

        baseline_cb = QCheckBox("Enable rolling baseline")
        baseline_cb.setChecked(cfg.ENABLE_ROLLING_BASELINE)
        det_form.addRow(baseline_cb)

        det_widget.setLayout(det_form)
        tabs.addTab(det_widget, "Detection")

        # ── Thresholds tab ──
        thr_widget = QWidget()
        thr_form = QFormLayout()

        disk_thresh = QDoubleSpinBox()
        disk_thresh.setRange(50.0, 99.0)
        disk_thresh.setSingleStep(1.0)
        disk_thresh.setDecimals(1)
        disk_thresh.setSuffix(" %")
        disk_thresh.setValue(cfg.DISK_THRESHOLD_PERCENT)
        thr_form.addRow("Disk Critical (predictive):", disk_thresh)

        proc_top = QSpinBox()
        proc_top.setRange(3, 50)
        proc_top.setValue(cfg.PROCESS_TOP_N)
        thr_form.addRow("Track Top N Processes:", proc_top)

        proc_sigma = QDoubleSpinBox()
        proc_sigma.setRange(1.0, 10.0)
        proc_sigma.setSingleStep(0.5)
        proc_sigma.setDecimals(1)
        proc_sigma.setValue(cfg.PROCESS_SIGMA_THRESHOLD)
        thr_form.addRow("Process σ Threshold:", proc_sigma)

        thr_widget.setLayout(thr_form)
        tabs.addTab(thr_widget, "Thresholds")

        # ── UI tab ──
        ui_widget = QWidget()
        ui_form = QFormLayout()

        theme_combo = QComboBox()
        theme_combo.addItems(["Dark", "Light", "System Default"])
        theme_idx = {"dark": 0, "light": 1, "system": 2}.get(_current_theme.value, 0)
        theme_combo.setCurrentIndex(theme_idx)
        ui_form.addRow("Default Theme:", theme_combo)

        markers_cb = QCheckBox("Show anomaly markers on timeline")
        markers_cb.setChecked(self._ui_state.get("show_anomaly_markers", True))
        ui_form.addRow(markers_cb)

        thresholds_cb = QCheckBox("Show threshold lines on timeline")
        thresholds_cb.setChecked(self._ui_state.get("show_threshold_lines", True))
        ui_form.addRow(thresholds_cb)

        rolling_cb = QCheckBox("Enable rolling average by default")
        rolling_cb.setChecked(cfg.UI_ROLLING_AVG_DEFAULT)
        ui_form.addRow(rolling_cb)

        ui_widget.setLayout(ui_form)
        tabs.addTab(ui_widget, "UI")

        # ── Alerting tab ──
        alert_widget = QWidget()
        alert_form = QFormLayout()

        webhook_edit = QLineEdit()
        webhook_edit.setPlaceholderText("https://hooks.slack.com/services/...")
        webhook_edit.setText(cfg.ALERT_WEBHOOK_URL)
        alert_form.addRow("Webhook URL:", webhook_edit)

        alert_sev_combo = QComboBox()
        alert_sev_combo.addItems(["Low", "Medium", "High"])
        idx = {"Low": 0, "Medium": 1, "High": 2}.get(cfg.ALERT_MIN_SEVERITY, 2)
        alert_sev_combo.setCurrentIndex(idx)
        alert_form.addRow("Minimum Severity:", alert_sev_combo)

        alert_cooldown = QSpinBox()
        alert_cooldown.setRange(30, 3600)
        alert_cooldown.setSuffix(" seconds")
        alert_cooldown.setValue(cfg.ALERT_COOLDOWN_SECONDS)
        alert_form.addRow("Alert Cooldown:", alert_cooldown)

        alert_widget.setLayout(alert_form)
        tabs.addTab(alert_widget, "Alerting")

        layout.addWidget(tabs)

        # Persistence checkbox
        persist_cb = QCheckBox("Save settings to database (persist across restarts)")
        persist_cb.setChecked(True)
        layout.addWidget(persist_cb)

        # Note
        note = QLabel(
            "<i>Changes apply immediately to running session.</i>"
        )
        note.setWordWrap(True)
        note.setStyleSheet("font-size: 8.5pt; padding: 4px;")
        layout.addWidget(note)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        layout.addWidget(btns)

        dlg.setLayout(layout)

        if dlg.exec() == QDialog.Accepted:
            # Apply to runtime config module
            cfg.SAMPLING_INTERVAL_SECONDS = sampling_spin.value()
            cfg.RETENTION_DAYS = retention_spin.value()
            cfg.ANOMALY_COOLDOWN_SECONDS = cooldown_spin.value()
            cfg.ANOMALY_SCORE_THRESHOLD = score_thresh.value()
            cfg.SEVERITY_HIGH = sev_high.value()
            cfg.SEVERITY_MEDIUM = sev_med.value()
            cfg.ANOMALY_CONTAMINATION = contam.value()
            cfg.DISK_THRESHOLD_PERCENT = disk_thresh.value()
            cfg.PROCESS_TOP_N = proc_top.value()
            cfg.PROCESS_SIGMA_THRESHOLD = proc_sigma.value()

            # New General options
            cfg.ENABLE_GPU_MONITORING = gpu_cb.isChecked()
            cfg.ENABLE_ANOMALY_NOTIFICATIONS = notif_cb.isChecked()

            # New Detection options
            cfg.ENABLE_MULTI_METRIC_CORRELATION = corr_cb.isChecked()
            cfg.ENABLE_ROLLING_BASELINE = baseline_cb.isChecked()

            # Alerting config
            cfg.ALERT_WEBHOOK_URL = webhook_edit.text().strip()
            cfg.ALERT_MIN_SEVERITY = alert_sev_combo.currentText()
            cfg.ALERT_COOLDOWN_SECONDS = alert_cooldown.value()

            # UI settings
            theme_name = ["dark", "light", "system"][theme_combo.currentIndex()]
            cfg.UI_DEFAULT_THEME = theme_name
            self._set_theme(theme_name)

            cfg.UI_SHOW_ANOMALY_MARKERS = markers_cb.isChecked()
            cfg.UI_SHOW_THRESHOLD_LINES = thresholds_cb.isChecked()
            cfg.UI_ROLLING_AVG_DEFAULT = rolling_cb.isChecked()

            # Update internal UI state and apply visibility
            self._ui_state["show_anomaly_markers"] = markers_cb.isChecked()
            self._ui_state["show_threshold_lines"] = thresholds_cb.isChecked()
            self._ui_state["show_rolling_avg"] = rolling_cb.isChecked()
            self._apply_timeline_visibility()

            # Update dashboard timer interval
            self.dashboard_timer.setInterval(cfg.SAMPLING_INTERVAL_SECONDS * 1000)
            self.timeline_timer.setInterval(cfg.SAMPLING_INTERVAL_SECONDS * 1000)

            # Update status strip
            self._status_sampling.setText(f"Sampling: {cfg.SAMPLING_INTERVAL_SECONDS}s")
            self._status_retention.setText(f"Retention: {cfg.RETENTION_DAYS}d")

            # Update score tooltip with new thresholds
            self.detail_score.setToolTip(
                "Anomaly Score Breakdown:\n"
                f"  • Isolation Forest: {cfg.ANOMALY_WEIGHT_ISO:.0%}\n"
                f"  • Z-score aggregate: {cfg.ANOMALY_WEIGHT_Z:.0%}\n"
                f"  • Trend/predictive risk: {cfg.ANOMALY_WEIGHT_TREND:.0%}\n"
                f"  • Context-aware model: {cfg.ANOMALY_WEIGHT_CONTEXT:.0%}\n\n"
                f"Score ≥ {cfg.SEVERITY_HIGH} → High severity\n"
                f"Score ≥ {cfg.SEVERITY_MEDIUM} → Medium severity\n"
                f"Score < {cfg.SEVERITY_MEDIUM} → Low severity"
            )

            # Persist to database if requested
            if persist_cb.isChecked() and self.database_manager is not None:
                settings_map = {
                    "SAMPLING_INTERVAL_SECONDS": str(cfg.SAMPLING_INTERVAL_SECONDS),
                    "RETENTION_DAYS": str(cfg.RETENTION_DAYS),
                    "ANOMALY_COOLDOWN_SECONDS": str(cfg.ANOMALY_COOLDOWN_SECONDS),
                    "ANOMALY_SCORE_THRESHOLD": str(cfg.ANOMALY_SCORE_THRESHOLD),
                    "SEVERITY_HIGH": str(cfg.SEVERITY_HIGH),
                    "SEVERITY_MEDIUM": str(cfg.SEVERITY_MEDIUM),
                    "ANOMALY_CONTAMINATION": str(cfg.ANOMALY_CONTAMINATION),
                    "DISK_THRESHOLD_PERCENT": str(cfg.DISK_THRESHOLD_PERCENT),
                    "PROCESS_TOP_N": str(cfg.PROCESS_TOP_N),
                    "PROCESS_SIGMA_THRESHOLD": str(cfg.PROCESS_SIGMA_THRESHOLD),
                    "ENABLE_GPU_MONITORING": str(cfg.ENABLE_GPU_MONITORING),
                    "ENABLE_ANOMALY_NOTIFICATIONS": str(cfg.ENABLE_ANOMALY_NOTIFICATIONS),
                    "ENABLE_MULTI_METRIC_CORRELATION": str(cfg.ENABLE_MULTI_METRIC_CORRELATION),
                    "ENABLE_ROLLING_BASELINE": str(cfg.ENABLE_ROLLING_BASELINE),
                    "ALERT_WEBHOOK_URL": cfg.ALERT_WEBHOOK_URL,
                    "ALERT_MIN_SEVERITY": cfg.ALERT_MIN_SEVERITY,
                    "ALERT_COOLDOWN_SECONDS": str(cfg.ALERT_COOLDOWN_SECONDS),
                    "UI_DEFAULT_THEME": cfg.UI_DEFAULT_THEME,
                    "UI_SHOW_ANOMALY_MARKERS": str(cfg.UI_SHOW_ANOMALY_MARKERS),
                    "UI_SHOW_THRESHOLD_LINES": str(cfg.UI_SHOW_THRESHOLD_LINES),
                    "UI_ROLLING_AVG_DEFAULT": str(cfg.UI_ROLLING_AVG_DEFAULT),
                }
                try:
                    for key, val in settings_map.items():
                        self.database_manager.set_setting(key, val)
                    logger.info("Settings persisted to database.")
                except Exception as exc:
                    logger.warning("Failed to persist settings: %s", exc)

            logger.info("Settings updated: sampling=%ds, threshold=%.2f",
                         cfg.SAMPLING_INTERVAL_SECONDS, cfg.ANOMALY_SCORE_THRESHOLD)

    def _show_about_dialog(self):
        """Show an About dialog with app version and system info."""
        p = get_palette(_current_theme)
        accent = p["accent"]
        text_muted = p["text_muted"]
        import platform
        py_ver = platform.python_version()
        os_name = platform.platform()
        qt_ver = "unknown"
        try:
            from PySide6 import __version__ as qt_ver
        except ImportError:
            pass

        html = (
            f"<h2 style='color:{accent}'>System Insight Engine</h2>"
            f"<p><b>Version:</b> 1.0.0</p>"
            f"<p><b>Python:</b> {py_ver}</p>"
            f"<p><b>PySide6:</b> {qt_ver}</p>"
            f"<p><b>OS:</b> {os_name}</p>"
            f"<hr>"
            f"<p>A desktop application for real-time system health monitoring, "
            f"anomaly detection, and predictive analysis.</p>"
            f"<p style='color:{text_muted}; font-size:9pt;'>"
            f"Built with PySide6, pyqtgraph, scikit-learn, and psutil.</p>"
        )
        msg = QMessageBox(self)
        msg.setWindowTitle("About System Insight Engine")
        msg.setTextFormat(Qt.RichText)
        msg.setText(html)
        msg.exec()

    # ── System tray / toast ──────────────────────────────────────────────

    def _setup_tray_icon(self) -> Optional[QSystemTrayIcon]:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return None
        p = get_palette(_current_theme)
        pix = QPixmap(64, 64)
        pix.fill(QColor(p["green"]))
        tray = QSystemTrayIcon(QIcon(pix), self)
        tray.setToolTip("System Insight Engine")
        menu = QMenu()
        menu.addAction("Show Window").triggered.connect(self._tray_show_window)
        menu.addAction("Quit").triggered.connect(QApplication.quit)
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
        if self._tray_icon is None:
            return
        icon_type = {
            "critical": QSystemTrayIcon.MessageIcon.Critical,
            "warning": QSystemTrayIcon.MessageIcon.Warning,
            "info": QSystemTrayIcon.MessageIcon.Information,
        }.get(severity, QSystemTrayIcon.MessageIcon.Information)
        self._tray_icon.showMessage(title, message, icon_type, 5000)

    # ══════════════════════════════════════════════════════════════════════
    # Dashboard Tab
    # ══════════════════════════════════════════════════════════════════════

    def create_dashboard_tab(self):
        dashboard = QWidget()
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 16, 20, 12)
        main_layout.setSpacing(14)
        self._dashboard_main_layout = main_layout

        # ── Top bar (spacer) ──
        top_bar = QHBoxLayout()
        top_bar.addStretch()
        main_layout.addLayout(top_bar)

        # ── Health gauge (left) + Metric cards (right) — single unified row ──
        top_row = QHBoxLayout()
        top_row.setSpacing(18)
        self._dashboard_top_row = top_row

        # Health gauge on the left
        gauge_container = QVBoxLayout()
        gauge_container.setAlignment(Qt.AlignCenter)
        self.health_gauge = _HealthGauge()
        self.health_gauge.setCursor(Qt.PointingHandCursor)
        self.health_gauge.setToolTip("Click for health score breakdown")
        self.health_gauge.mouseReleaseEvent = self._on_health_gauge_clicked
        gauge_label = QLabel("System Health")
        gauge_label.setAlignment(Qt.AlignCenter)
        gauge_label.setProperty("class", "section-header")
        gauge_container.addWidget(self.health_gauge, alignment=Qt.AlignCenter)
        gauge_container.addWidget(gauge_label)
        top_row.addLayout(gauge_container)

        # Metric cards on the right
        cards_layout = QVBoxLayout()
        cards_layout.setSpacing(10)
        self._dashboard_cards_layout_outer = cards_layout

        cards_row = QHBoxLayout()
        cards_row.setSpacing(14)
        self._dashboard_cards_layout = cards_row

        self.cpu_card = _MetricCard("CPU")
        self.ram_card = _MetricCard("RAM")
        self.disk_card = _MetricCard("Disk")
        self.gpu_card = _MetricCard("GPU")

        for card in (self.cpu_card, self.ram_card, self.disk_card, self.gpu_card):
            cards_row.addWidget(card, 1)
        cards_layout.addLayout(cards_row)

        top_row.addLayout(cards_layout, stretch=1)
        main_layout.addLayout(top_row)

        # ── Recommendations card (promoted to right below health+cards) ──
        rec_card = QFrame()
        rec_card.setProperty("class", "rec-card")
        rec_card.setGraphicsEffect(_shadow(blur=16, dy=3, alpha=35))
        rec_layout = QVBoxLayout()
        rec_layout.setSpacing(6)
        rec_layout.setContentsMargins(14, 12, 14, 12)

        rec_header = QLabel("\U0001f4a1  System Recommendations")
        rec_header.setProperty("class", "section-header")
        rec_layout.addWidget(rec_header)

        self._rec_items_layout = QVBoxLayout()
        self._rec_items_layout.setSpacing(4)

        self._rec_label_1 = QLabel("\u2022  Monitoring system health\u2026")
        self._rec_label_1.setWordWrap(True)
        self._rec_label_1.setProperty("class", "subtitle")
        self._rec_label_2 = QLabel("")
        self._rec_label_2.setWordWrap(True)
        self._rec_label_2.setProperty("class", "subtitle")
        self._rec_label_3 = QLabel("")
        self._rec_label_3.setWordWrap(True)
        self._rec_label_3.setProperty("class", "subtitle")

        self._rec_items_layout.addWidget(self._rec_label_1)
        self._rec_items_layout.addWidget(self._rec_label_2)
        self._rec_items_layout.addWidget(self._rec_label_3)
        rec_layout.addLayout(self._rec_items_layout)

        rec_card.setLayout(rec_layout)
        main_layout.addWidget(rec_card)

        # ── Summary card + Action buttons (horizontal) ──
        mid_layout = QHBoxLayout()
        mid_layout.setSpacing(18)
        self._dashboard_mid_layout = mid_layout

        # Summary card
        summary_card = QFrame()
        summary_card.setProperty("class", "summary-card")
        summary_card.setGraphicsEffect(_shadow(blur=18, dy=3, alpha=35))
        summary_layout = QVBoxLayout()
        summary_layout.setSpacing(6)
        self._dashboard_summary_layout = summary_layout

        self.anomaly_today_label = QLabel("Anomalies today: 0")
        self.anomaly_hour_label = QLabel("Last hour: 0")
        self.process_label = QLabel("Running Processes: --")
        self.top_process_label = QLabel("Top Process: --")
        self.health_reason_label = QLabel("Status: system operating normally")
        self.health_reason_label.setWordWrap(True)
        self.health_reason_label.setProperty("class", "status-reason")

        # Top processes table (top 5 by CPU)
        self._top_procs_label = QLabel("")
        self._top_procs_label.setTextFormat(Qt.RichText)
        self._top_procs_label.setWordWrap(True)
        self._top_procs_label.setStyleSheet("font-size: 9pt; padding: 2px 0;")

        # Uptime & last reboot (promoted from footer)
        boot_time = datetime.fromtimestamp(psutil.boot_time())
        uptime = datetime.now() - boot_time
        hours_up, remainder = divmod(int(uptime.total_seconds()), 3600)
        mins_up = remainder // 60
        self._uptime_label = QLabel(
            f"\u23f1  Uptime: {hours_up}h {mins_up}m  \u2502  "
            f"Last boot: {boot_time.strftime('%d %b %Y %H:%M')}"
        )
        self._uptime_label.setStyleSheet("font-size: 9.5pt; font-weight: 500;")

        for lbl in (self._uptime_label, self.anomaly_today_label, self.anomaly_hour_label,
                     self.process_label, self.top_process_label,
                     self.health_reason_label):
            summary_layout.addWidget(lbl)
        summary_layout.addWidget(self._top_procs_label)

        summary_card.setLayout(summary_layout)
        mid_layout.addWidget(summary_card, stretch=1)

        # Action buttons (vertical stack)
        btn_layout = QVBoxLayout()
        btn_layout.setAlignment(Qt.AlignCenter)
        btn_layout.setSpacing(10)
        self._dashboard_btn_layout = btn_layout

        self.report_btn = QPushButton("Generate Report  (Ctrl+R)")
        self.report_btn.setMinimumWidth(220)
        self.report_btn.setMinimumHeight(38)
        self.report_btn.clicked.connect(self._generate_report)

        self.export_btn = QPushButton("Export Data")
        self.export_btn.setMinimumWidth(220)
        self.export_btn.setMinimumHeight(38)
        self.export_btn.setProperty("class", "secondary")
        self.export_btn.clicked.connect(self._export_data)

        btn_layout.addWidget(self.report_btn)
        btn_layout.addWidget(self.export_btn)
        mid_layout.addLayout(btn_layout)

        main_layout.addLayout(mid_layout)

        # ── Recent Activity section ──
        activity_card = QFrame()
        activity_card.setProperty("class", "card")
        activity_card.setGraphicsEffect(_shadow(blur=16, dy=3, alpha=35))
        activity_layout = QVBoxLayout()
        activity_layout.setSpacing(8)
        activity_layout.setContentsMargins(12, 12, 12, 12)
        self._dashboard_activity_layout = activity_layout

        # Header row with severity legend
        activity_header_row = QHBoxLayout()
        activity_header = QLabel("Recent Activity")
        activity_header.setProperty("class", "section-header")
        activity_header_row.addWidget(activity_header)
        activity_header_row.addStretch()

        # Severity legend chips
        p = get_palette(_current_theme)
        self._dashboard_sev_chips = []
        for sev_name, sev_color in [("High", p["red"]), ("Medium", p["orange"]), ("Low", p["yellow"])]:
            chip = QLabel(f"<span style='color:{sev_color};'>\u25cf</span> {sev_name}")
            chip.setStyleSheet("font-size: 8.5pt; margin-left: 6px;")
            chip.setProperty("sev_name", sev_name)
            activity_header_row.addWidget(chip)
            self._dashboard_sev_chips.append(chip)
        activity_layout.addLayout(activity_header_row)

        # Column header row
        col_header = QLabel(
            "  Severity  \u2502  Time                \u2502  Score    \u2502  Status"
        )
        col_header.setFont(_mono_font(8))
        col_header.setStyleSheet(f"color: {p['text_muted']}; padding: 4px 0; border-bottom: 1px solid {p['border']};")
        self._activity_col_header = col_header
        activity_layout.addWidget(col_header)

        self._recent_activity_list = QListWidget()
        self._recent_activity_list.setMinimumHeight(120)
        self._recent_activity_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._recent_activity_list.setStyleSheet(
            "QListWidget { border: none; background: transparent; }"
            f"QListWidget::item {{ padding: 8px 0; }}"
        )
        activity_layout.addWidget(self._recent_activity_list)
        activity_card.setLayout(activity_layout)
        main_layout.addWidget(activity_card)

        # ── System Info row ──
        info_card = QFrame()
        info_card.setProperty("class", "card")
        info_card.setGraphicsEffect(_shadow(blur=14, dy=3, alpha=30))
        info_layout = QHBoxLayout()
        info_layout.setContentsMargins(14, 8, 14, 8)
        self._dashboard_info_layout = info_layout

        import platform
        os_info = f"{platform.system()} {platform.release()}"
        py_info = platform.python_version()

        self._sys_os_label = QLabel(f"OS: {os_info}")
        self._sys_os_label.setProperty("class", "subtitle")
        self._sys_python_label = QLabel(f"Python: {py_info}")
        self._sys_python_label.setProperty("class", "subtitle")
        self._sys_uptime_label = QLabel(f"Uptime: {hours_up}h {mins_up}m")
        self._sys_uptime_label.setProperty("class", "subtitle")
        self._sys_cores_label = QLabel(f"Cores: {psutil.cpu_count(logical=True)}")
        self._sys_cores_label.setProperty("class", "subtitle")
        self._sys_ram_total_label = QLabel(
            f"Total RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB"
        )
        self._sys_ram_total_label.setProperty("class", "subtitle")

        for lbl in (self._sys_os_label, self._sys_python_label,
                     self._sys_uptime_label, self._sys_cores_label,
                     self._sys_ram_total_label):
            info_layout.addWidget(lbl)
        info_layout.addStretch()

        info_card.setLayout(info_layout)
        main_layout.addWidget(info_card)

        dashboard.setLayout(main_layout)
        self.tab_widget.addTab(dashboard, "Dashboard")

    def refresh_dashboard(self):
        metrics = None
        if self.database_manager:
            try:
                metrics = self.database_manager.get_latest_metrics()
            except Exception:
                metrics = None

        p = get_palette(_current_theme)

        if metrics:
            cpu = metrics["cpu_percent"]
            ram = metrics["ram_percent"]
            disk = metrics["disk_percent"]

            # Contextual subtitles with capacity info
            total_ram_gb = psutil.virtual_memory().total / (1024**3)
            used_ram_gb = total_ram_gb * ram / 100
            try:
                total_disk_gb = psutil.disk_usage('/').total / (1024**3)
            except OSError:
                total_disk_gb = psutil.disk_usage('C:\\').total / (1024**3)
            used_disk_gb = total_disk_gb * disk / 100
            cores = psutil.cpu_count(logical=True)

            self.cpu_card.set_value(f"{cpu:.1f}%", subtitle=f"{cores} logical cores")
            self.ram_card.set_value(f"{ram:.1f}%", subtitle=f"{used_ram_gb:.1f} / {total_ram_gb:.1f} GB")
            self.disk_card.set_value(f"{disk:.1f}%", subtitle=f"{used_disk_gb:.0f} / {total_disk_gb:.0f} GB")

            # Add to sparklines
            self.cpu_card.add_sparkline_value(cpu)
            self.ram_card.add_sparkline_value(ram)
            self.disk_card.add_sparkline_value(disk)

            # Color thresholds
            for val, card in [(cpu, self.cpu_card), (ram, self.ram_card), (disk, self.disk_card)]:
                if val > UI_THRESHOLD_CRITICAL:
                    card.set_color(p["red"])
                elif val > UI_THRESHOLD_WARNING:
                    card.set_color(p["orange"])
                else:
                    card.set_color(p["text"])

            # Trend arrows
            if self._prev_metrics:
                for key, card in [("cpu_percent", self.cpu_card), ("ram_percent", self.ram_card),
                                  ("disk_percent", self.disk_card)]:
                    prev_val = self._prev_metrics.get(key, 0)
                    curr_val = metrics.get(key, 0)
                    delta = curr_val - prev_val
                    if abs(delta) < 0.5:
                        card.set_trend("stable", 0)
                    elif delta > 0:
                        card.set_trend("up", delta)
                    else:
                        card.set_trend("down", delta)

            self._prev_metrics = metrics

            self.process_label.setText(f"Running Processes: {metrics['process_count']}")

            if metrics.get("top_process_name"):
                mem_str = f" ({metrics['top_process_memory_mb']:.1f} MB)" if metrics.get("top_process_memory_mb") else ""
                self.top_process_label.setText(f"Top Process: {metrics['top_process_name']}{mem_str}")
            else:
                self.top_process_label.setText("Top Process: --")

            # Populate top-5 processes table
            self._refresh_top_processes()

            gpu_percent = metrics.get("gpu_percent")
            gpu_name = metrics.get("gpu_name")

            if gpu_percent is not None:
                self.gpu_card.set_value(f"{gpu_percent:.1f}%", subtitle=gpu_name or "")
                self.gpu_card.add_sparkline_value(gpu_percent)
                if gpu_percent > UI_THRESHOLD_CRITICAL:
                    self.gpu_card.set_color(p["red"])
                elif gpu_percent > UI_THRESHOLD_WARNING:
                    self.gpu_card.set_color(p["orange"])
                else:
                    self.gpu_card.set_color(p["text"])
            else:
                self.gpu_card.set_value("N/A", subtitle="Not detected")
                self.gpu_card.set_color(p["text_muted"])

            try:
                ts = datetime.fromisoformat(metrics["timestamp"])
                self._status_last_sample.setText(f"Last sample: {ts.strftime('%H:%M:%S')}")
            except Exception:
                pass
        else:
            for card in (self.cpu_card, self.ram_card, self.disk_card, self.gpu_card):
                card.set_value("--")
                card.set_color(p["text_muted"])
            self.process_label.setText("Running Processes: --")
            self.top_process_label.setText("Top Process: --")

        # Update uptime dynamically
        try:
            boot_time = datetime.fromtimestamp(psutil.boot_time())
            uptime = datetime.now() - boot_time
            hours_up, remainder = divmod(int(uptime.total_seconds()), 3600)
            mins_up = remainder // 60
            self._uptime_label.setText(
                f"\u23f1  Uptime: {hours_up}h {mins_up}m  \u2502  "
                f"Last boot: {boot_time.strftime('%d %b %Y %H:%M')}"
            )
            self._sys_uptime_label.setText(f"Uptime: {hours_up}h {mins_up}m")
        except Exception:
            pass

        # Integrate per-partition info into the Disk card
        self._refresh_disk_partitions_inline()

        self._refresh_anomaly_counts()
        self._refresh_recent_activity()
        self._refresh_recommendations()

    def _refresh_top_processes(self):
        """Populate top-5 processes table by CPU usage."""
        try:
            procs = []
            for proc in psutil.process_iter(['name', 'cpu_percent', 'memory_info']):
                try:
                    info = proc.info
                    cpu_p = info.get('cpu_percent') or 0
                    mem_mb = (info.get('memory_info').rss / (1024 * 1024)) if info.get('memory_info') else 0
                    name = info.get('name') or '?'
                    procs.append((name, cpu_p, mem_mb))
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            # Sort by CPU descending, take top 5
            procs.sort(key=lambda x: x[1], reverse=True)
            top5 = procs[:5]

            if not top5:
                self._top_procs_label.setText("")
                return

            p = get_palette(_current_theme)
            text_muted = p["text_muted"]
            rows_html = []
            for name, cpu_p, mem_mb in top5:
                short_name = (name[:20] + "\u2026") if len(name) > 20 else name
                rows_html.append(
                    f"<tr>"
                    f"<td style='padding:1px 6px;'>{short_name}</td>"
                    f"<td style='padding:1px 6px; text-align:right;'>{cpu_p:.1f}%</td>"
                    f"<td style='padding:1px 6px; text-align:right; color:{text_muted};'>"
                    f"{mem_mb:.0f} MB</td>"
                    f"</tr>"
                )

            header_color = p["accent"]
            html = (
                f"<table style='font-size:8.5pt; width:100%;'>"
                f"<tr style='color:{header_color}; font-weight:bold;'>"
                f"<td style='padding:1px 6px;'>Process</td>"
                f"<td style='padding:1px 6px; text-align:right;'>CPU</td>"
                f"<td style='padding:1px 6px; text-align:right;'>RAM</td></tr>"
                + "".join(rows_html)
                + "</table>"
            )
            self._top_procs_label.setText(html)
        except Exception:
            self._top_procs_label.setText("")

    def _refresh_disk_partitions_inline(self):
        """Show per-partition breakdown inside the Disk card's subtitle + tooltip."""
        try:
            partitions = []
            for part in psutil.disk_partitions(all=False):
                if 'cdrom' in part.opts or part.fstype == '':
                    continue
                try:
                    usage = psutil.disk_usage(part.mountpoint)
                    partitions.append({
                        'mountpoint': part.mountpoint,
                        'total_gb': usage.total / (1024 ** 3),
                        'used_gb': usage.used / (1024 ** 3),
                        'percent': usage.percent,
                    })
                except (PermissionError, OSError):
                    continue

            if not partitions:
                return

            p = get_palette(_current_theme)

            # Build a compact subtitle: "C: 67% | D: 42%"
            subtitle_parts = []
            for part in partitions:
                mp = part['mountpoint'].rstrip('\\/')
                if not mp:
                    mp = '/'
                subtitle_parts.append(f"{mp} {part['percent']:.0f}%")
            self.disk_card._subtitle.setText("  \u2502  ".join(subtitle_parts))

            # Build a rich HTML tooltip with mini bars per partition
            tip_lines = ['<div style="padding:4px 2px; line-height:1.6;">']
            tip_lines.append('<b>Disk Partitions</b><br/>')
            for part in partitions:
                pct = part['percent']
                color = (p['red'] if pct > UI_THRESHOLD_CRITICAL
                         else p['orange'] if pct > UI_THRESHOLD_WARNING
                         else p['green'])
                bar_w = int(min(120, max(4, pct * 1.2)))
                mp = part['mountpoint'].rstrip('\\/')
                if not mp:
                    mp = '/'
                tip_lines.append(
                    f'<span style="font-weight:bold;">{mp}</span>&nbsp;&nbsp;'
                    f'<span style="display:inline-block; background:{color}; '
                    f'height:10px; width:{bar_w}px; border-radius:3px; '
                    f'vertical-align:middle;"></span>&nbsp;'
                    f'<span style="color:{color};">{pct:.1f}%</span>&nbsp;'
                    f'<span style="color:{p["text_muted"]};">{part["used_gb"]:.1f}/{part["total_gb"]:.0f} GB</span>'
                    f'<br/>'
                )
            tip_lines.append('</div>')
            self.disk_card.setToolTip(''.join(tip_lines))

        except Exception:
            pass

    def _on_health_gauge_clicked(self, event):
        """Show health score breakdown dialog when gauge is clicked."""
        info = self._health_info
        if not info:
            QMessageBox.information(self, "Health Breakdown", "No health data available yet.")
            return

        p = get_palette(_current_theme)
        accent = p["accent"]
        text_muted = p["text_muted"]
        red = p["red"]
        orange = p["orange"]
        score = info.get("health_score", 100)
        status = info.get("status", "Stable")
        reason = info.get("reason", "system operating normally")
        bd = info.get("breakdown", {})

        lines = [f"<h2 style='color:{accent}'>Health Score: {score:.0f}/100 ({status})</h2>"]
        lines.append(f"<p>{reason}</p><hr>")

        if bd:
            lines.append("<h3>Component Scores</h3><table style='font-size:11pt; width:100%'>")
            component_icons = {"cpu": "\U0001f9e0 CPU", "ram": "\U0001f4be RAM",
                               "disk": "\U0001f4bf Disk", "gpu": "\u26a1 GPU"}
            component_colors = {"cpu": p["card_cpu"], "ram": p["card_ram"],
                                "disk": p["card_disk"], "gpu": p["card_gpu"]}
            for key in ["cpu", "ram", "disk", "gpu"]:
                entry = bd.get(key)
                if entry:
                    sub = entry.get("sub_score", 0)
                    pct = entry.get("pct", 0)
                    weight = entry.get("weight", 0)
                    color = component_colors.get(key, p["text"])
                    bar_pct = int(sub)
                    spaces = '&nbsp;' * max(1, bar_pct // 5)
                    lines.append(
                        f"<tr><td style='color:{color}; font-weight:bold; padding:4px 8px;'>"
                        f"{component_icons.get(key, key)}</td>"
                        f"<td style='padding:4px 8px;'>{sub:.0f}/100</td>"
                        f"<td style='padding:4px 8px; color:{text_muted};'>"
                        f"({pct:.0f}% used, weight {weight:.0%})</td>"
                        f"<td style='padding:4px 8px;'>"
                        f"<span style='background:{color}; padding:2px; border-radius:2px;'>"
                        f"{spaces}</span></td></tr>"
                    )
            lines.append("</table>")

            anom_pen = bd.get("anomaly_penalty", 0)
            proc_pen = bd.get("process_penalty", 0)
            if anom_pen > 0 or proc_pen > 0:
                lines.append("<h3>Penalties</h3><ul>")
                if anom_pen > 0:
                    lines.append(f"<li style='color:{red}'>Anomaly penalty: -{anom_pen:.1f}</li>")
                if proc_pen > 0:
                    lines.append(f"<li style='color:{orange}'>Process penalty: -{proc_pen:.1f}</li>")
                lines.append("</ul>")

        msg = QMessageBox(self)
        msg.setWindowTitle("Health Score Breakdown")
        msg.setTextFormat(Qt.RichText)
        msg.setText("".join(lines))
        msg.exec()

    def _refresh_recommendations(self):
        """Build top-3 actionable recommendations based on current state."""
        recs: List[str] = []
        p = get_palette(_current_theme)

        if self.database_manager:
            try:
                latest = self.database_manager.get_latest_metrics()
            except Exception:
                latest = None
        else:
            latest = None

        if latest:
            cpu = latest.get("cpu_percent", 0) or 0
            ram = latest.get("ram_percent", 0) or 0
            disk_v = latest.get("disk_percent", 0) or 0

            if disk_v > UI_THRESHOLD_CRITICAL - 5:
                recs.append(f"\u26a0  Disk at {disk_v:.0f}% — Consider cleaning temp files or archiving data.")
            if ram > UI_THRESHOLD_WARNING + 5:
                recs.append(f"\u26a0  RAM at {ram:.0f}% — Close unused applications to free memory.")
            if cpu > UI_THRESHOLD_WARNING + 5:
                recs.append(f"\u26a0  CPU at {cpu:.0f}% — Check for runaway processes in Task Manager.")

        # Anomaly-based recs
        try:
            now = datetime.now()
            h_ago = (now - timedelta(hours=1)).isoformat()
            hour_anoms = self.database_manager.get_anomalies_in_range(h_ago, now.isoformat()) if self.database_manager else []
            if len(hour_anoms) > 5:
                recs.append(f"\U0001f50d  {len(hour_anoms)} anomalies in the last hour — review the Insights tab.")
            elif len(hour_anoms) == 0 and latest:
                recs.append("\u2705  No anomalies detected recently — system looks healthy.")
        except Exception:
            pass

        # Health-based recs
        info = self._health_info
        if info:
            score = info.get("health_score", 100)
            if score < 60:
                reason = info.get("reason", "")
                recs.append(f"\U0001f6a8  Health score is {score:.0f} — {reason}.")

        # Backfill to 3
        while len(recs) < 3:
            defaults = [
                "\U0001f4c8  All systems nominal. Keep monitoring for trends.",
                "\U0001f504  Generate a report (Ctrl+R) for offline analysis.",
                "\u2139\ufe0f  Tip: Click any point on the Timeline chart to time-travel to that moment.",
            ]
            for d in defaults:
                if d not in recs:
                    recs.append(d)
                    break
            else:
                break

        labels = [self._rec_label_1, self._rec_label_2, self._rec_label_3]
        for i, lbl in enumerate(labels):
            if i < len(recs):
                lbl.setText(recs[i])
                lbl.setVisible(True)
            else:
                lbl.setVisible(False)

    def _refresh_recent_activity(self):
        """Populate the Recent Activity list on the dashboard."""
        if not self.database_manager:
            return
        try:
            anomalies = self.database_manager.get_recent_anomalies(limit=8)
            self._recent_activity_list.clear()
            p = get_palette(_current_theme)
            sev_colors = {"High": p["red"], "Medium": p["orange"], "Low": p["yellow"]}
            for a in anomalies:
                ts = a.get("timestamp", "")
                sev = a.get("severity", "Low")
                score = a.get("anomaly_score", 0)
                status = a.get("status", "active")
                try:
                    dt = datetime.fromisoformat(ts)
                    ts_str = dt.strftime("%d %b %H:%M:%S")
                except Exception:
                    ts_str = ts[:19]
                color = sev_colors.get(sev, p["text_dim"])
                status_icon = {"active": "\u26a0", "acknowledged": "\u2714",
                               "snoozed": "\u23f8", "dismissed": "\u2716"}.get(status, "\u2022")
                item = QListWidgetItem(
                    f"  {sev:<6}  \u2502  {ts_str}  \u2502  {score:.3f}  \u2502  {status_icon} {status}"
                )
                item.setForeground(QColor(color))
                item.setFont(_mono_font(9))
                item.setSizeHint(QSize(1, 30))
                self._recent_activity_list.addItem(item)
            if not anomalies:
                item = QListWidgetItem("  No anomalies detected yet.")
                item.setForeground(QColor(p["text_muted"]))
                item.setFont(_ui_font(9))
                item.setSizeHint(QSize(1, 30))
                self._recent_activity_list.addItem(item)
        except Exception:
            pass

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

    # ══════════════════════════════════════════════════════════════════════
    # Health gauge
    # ══════════════════════════════════════════════════════════════════════

    def _compute_health_bg(self):
        if not self.database_manager:
            return
        threading.Thread(target=self._health_worker, daemon=True).start()

    def _health_worker(self):
        try:
            from analysis.health_score import HealthScorer
            from analysis.process_baseline import get_process_anomalies

            scorer = HealthScorer()

            # Current resource utilization
            latest = self.database_manager.get_latest_metrics()
            if not latest:
                return
            cpu_pct = latest.get("cpu_percent", 0) or 0
            ram_pct = latest.get("ram_percent", 0) or 0
            disk_pct = latest.get("disk_percent", 0) or 0
            gpu_pct = latest.get("gpu_percent")

            # Recent anomaly count (secondary signal)
            now = datetime.now()
            start_hour = (now - timedelta(hours=1)).isoformat()
            end = now.isoformat()
            anomalies_hour = self.database_manager.get_anomalies_in_range(start_hour, end)
            anomaly_count = len(anomalies_hour)

            # Process anomalies (secondary signal)
            try:
                proc_anomalies = get_process_anomalies(self.database_manager)
                proc_count = len(proc_anomalies)
            except Exception:
                proc_count = 0

            result = scorer.compute(
                cpu_pct=cpu_pct,
                ram_pct=ram_pct,
                disk_pct=disk_pct,
                gpu_pct=gpu_pct,
                anomaly_count_hour=anomaly_count,
                process_anomaly_count=proc_count,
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

        # Build rich tooltip breakdown
        bd = info.get("breakdown", {})
        tip_lines = [f"Health Score: {score}/100  ({status})", ""]
        if bd:
            tip_lines.append("Component Scores:")
            for key, label in [("cpu", "CPU"), ("ram", "RAM"), ("disk", "Disk"), ("gpu", "GPU")]:
                entry = bd.get(key)
                if entry:
                    tip_lines.append(f"  {label}: {entry['sub_score']}/100  ({entry['pct']:.0f}% used)")
            tip_lines.append("")
            anom_pen = bd.get("anomaly_penalty", 0)
            proc_pen = bd.get("process_penalty", 0)
            if anom_pen > 0 or proc_pen > 0:
                tip_lines.append("Penalties:")
                if anom_pen > 0:
                    tip_lines.append(f"  Anomalies: −{anom_pen}")
                if proc_pen > 0:
                    tip_lines.append(f"  Processes: −{proc_pen}")
                tip_lines.append("")
        if reason and reason != "system operating normally":
            tip_lines.append(f"Reason: {reason}")
        self.health_gauge.setToolTip("\n".join(tip_lines))

        # Update tray icon colour
        if self._tray_icon is not None:
            p = get_palette(_current_theme)
            color = p["green"] if score >= 70 else (p["yellow"] if score >= 40 else p["red"])
            pix = QPixmap(64, 64)
            pix.fill(QColor(color))
            self._tray_icon.setIcon(QIcon(pix))

        # Toast notification on degradation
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

    # ══════════════════════════════════════════════════════════════════════
    # Report generation
    # ══════════════════════════════════════════════════════════════════════

    def _generate_report(self):
        self.report_btn.setEnabled(False)
        self.report_btn.setText("Generating...")
        threading.Thread(target=self._report_worker, daemon=True).start()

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
        self.report_btn.setText("Generate Report  (Ctrl+R)")
        QMessageBox.information(self, "Report Generated", f"Saved to:\n{path}")

    def _on_report_error(self, msg: str):
        self.report_btn.setEnabled(True)
        self.report_btn.setText("Generate Report  (Ctrl+R)")
        QMessageBox.warning(self, "Report Error", f"Failed to generate report:\n{msg}")

    # ══════════════════════════════════════════════════════════════════════
    # Export (JSON / CSV)
    # ══════════════════════════════════════════════════════════════════════

    def _export_data(self):
        if not self.database_manager:
            QMessageBox.warning(self, "Export", "No database connected.")
            return

        # ── Export pre-dialog ──
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QSpinBox, QCheckBox, QGroupBox, QRadioButton

        dlg = QDialog(self)
        dlg.setWindowTitle("Export Data")
        dlg.setMinimumWidth(400)
        dlg_layout = QVBoxLayout()
        dlg_layout.setSpacing(12)

        # Format selection
        fmt_group = QGroupBox("Export Format")
        fmt_layout = QHBoxLayout()
        self._export_json_radio = QRadioButton("JSON")
        self._export_csv_radio = QRadioButton("CSV")
        self._export_json_radio.setChecked(True)
        fmt_layout.addWidget(self._export_json_radio)
        fmt_layout.addWidget(self._export_csv_radio)
        fmt_group.setLayout(fmt_layout)
        dlg_layout.addWidget(fmt_group)

        # Date range
        range_group = QGroupBox("Data Range")
        range_layout = QHBoxLayout()
        range_label = QLabel("Last")
        self._export_days_spin = QSpinBox()
        self._export_days_spin.setRange(1, 365)
        self._export_days_spin.setValue(7)
        range_days_label = QLabel("days")
        range_layout.addWidget(range_label)
        range_layout.addWidget(self._export_days_spin)
        range_layout.addWidget(range_days_label)
        range_layout.addStretch()
        range_group.setLayout(range_layout)
        dlg_layout.addWidget(range_group)

        # Data selection
        data_group = QGroupBox("Include")
        data_layout = QVBoxLayout()
        self._export_metrics_cb = QCheckBox("System Metrics")
        self._export_metrics_cb.setChecked(True)
        self._export_anomalies_cb = QCheckBox("Anomalies")
        self._export_anomalies_cb.setChecked(True)
        self._export_baselines_cb = QCheckBox("Process Baselines")
        self._export_baselines_cb.setChecked(False)
        data_layout.addWidget(self._export_metrics_cb)
        data_layout.addWidget(self._export_anomalies_cb)
        data_layout.addWidget(self._export_baselines_cb)
        data_group.setLayout(data_layout)
        dlg_layout.addWidget(data_group)

        # Buttons
        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.accepted.connect(dlg.accept)
        btn_box.rejected.connect(dlg.reject)
        dlg_layout.addWidget(btn_box)

        dlg.setLayout(dlg_layout)
        if dlg.exec() != QDialog.Accepted:
            return

        # Gather export parameters
        use_csv = self._export_csv_radio.isChecked()
        days = self._export_days_spin.value()
        include_metrics = self._export_metrics_cb.isChecked()
        include_anomalies = self._export_anomalies_cb.isChecked()
        include_baselines = self._export_baselines_cb.isChecked()
        ext = "csv" if use_csv else "json"

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Data", str(Path.home() / f"system_insight_export.{ext}"),
            f"{'CSV' if use_csv else 'JSON'} Files (*.{ext})",
        )
        if not path:
            return

        try:
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            now_iso = datetime.now().isoformat()

            metrics = []
            anomalies = []
            baselines = []

            if include_metrics:
                all_metrics = self.database_manager.get_recent_metrics(limit=999999)
                metrics = [m for m in all_metrics if m.get("timestamp", "") >= cutoff]
            if include_anomalies:
                anomalies = self.database_manager.get_anomalies_in_range(cutoff, now_iso)
            if include_baselines:
                baselines = self.database_manager.get_all_process_baselines()

            if use_csv:
                if metrics:
                    with open(path, "w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
                        writer.writeheader()
                        writer.writerows(metrics)
                if anomalies:
                    anom_path = path.replace(".csv", "_anomalies.csv")
                    with open(anom_path, "w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=list(anomalies[0].keys()))
                        writer.writeheader()
                        writer.writerows(anomalies)
                if baselines:
                    base_path = path.replace(".csv", "_baselines.csv")
                    with open(base_path, "w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=list(baselines[0].keys()))
                        writer.writeheader()
                        writer.writerows(baselines)
            else:
                data = {
                    "exported_at": datetime.now().isoformat(),
                    "date_range_days": days,
                }
                if include_metrics:
                    data["metrics_count"] = len(metrics)
                    data["metrics"] = metrics
                if include_anomalies:
                    data["anomalies_count"] = len(anomalies)
                    data["anomalies"] = anomalies
                if include_baselines:
                    data["baselines_count"] = len(baselines)
                    data["baselines"] = baselines
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, default=str)

            summary_parts = []
            if metrics:
                summary_parts.append(f"{len(metrics)} metrics")
            if anomalies:
                summary_parts.append(f"{len(anomalies)} anomalies")
            if baselines:
                summary_parts.append(f"{len(baselines)} baselines")
            QMessageBox.information(
                self, "Export Complete",
                f"Exported {', '.join(summary_parts)} ({days} days) to:\n{path}"
            )
        except Exception as exc:
            QMessageBox.warning(self, "Export Error", str(exc))

    # ══════════════════════════════════════════════════════════════════════
    # Timeline Tab (pyqtgraph)
    # ══════════════════════════════════════════════════════════════════════

    def create_timeline_tab(self):
        timeline_widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 8)
        self._timeline_layout = layout

        # ── Toolbar row 1: Window + Zoom ──
        toolbar1 = QHBoxLayout()
        toolbar1.setAlignment(Qt.AlignLeft)

        window_label = QLabel("Window:")
        window_label.setProperty("class", "subtitle")
        toolbar1.addWidget(window_label)
        self.timeline_combo = QComboBox()
        self.timeline_combo.addItems(["15 min", "60 min", "6 hours", "24 hours"])
        self.timeline_combo.setCurrentIndex(1)
        self.timeline_combo.currentIndexChanged.connect(self._on_timeline_window_changed)
        toolbar1.addWidget(self.timeline_combo)

        toolbar1.addSpacing(12)

        # Zoom controls
        for label, slot in [("🔍+", self._zoom_in), ("🔍−", self._zoom_out), ("↺ Reset", self._reset_timeline_zoom)]:
            btn = QPushButton(label)
            btn.setProperty("class", "secondary")
            btn.setFixedHeight(28)
            btn.setFixedWidth(70)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(slot)
            toolbar1.addWidget(btn)

        toolbar1.addSpacing(12)

        # Snap to next anomaly
        snap_btn = QPushButton("⏭ Anomaly")
        snap_btn.setProperty("class", "secondary")
        snap_btn.setFixedHeight(28)
        snap_btn.setFixedWidth(100)
        snap_btn.setCursor(Qt.PointingHandCursor)
        snap_btn.setToolTip("Jump to the next anomaly marker")
        snap_btn.clicked.connect(self._snap_to_next_anomaly)
        toolbar1.addWidget(snap_btn)

        # Time range label (right-aligned)
        toolbar1.addStretch()
        self._timeline_range_label = QLabel("")
        self._timeline_range_label.setProperty("class", "subtitle")
        toolbar1.addWidget(self._timeline_range_label)

        layout.addLayout(toolbar1)

        # ── Toolbar row 2: Toggles + Overlay ──
        toolbar2 = QHBoxLayout()
        toolbar2.setAlignment(Qt.AlignLeft)

        from PySide6.QtWidgets import QCheckBox
        self._markers_cb = QCheckBox("Anomaly Markers")
        self._markers_cb.setChecked(self._ui_state.get("show_anomaly_markers", True))
        self._markers_cb.setToolTip("Show/hide anomaly markers on all charts")
        self._markers_cb.stateChanged.connect(self._toggle_anomaly_markers)
        toolbar2.addWidget(self._markers_cb)

        self._thresholds_cb = QCheckBox("Threshold Lines")
        self._thresholds_cb.setChecked(self._ui_state.get("show_threshold_lines", True))
        self._thresholds_cb.setToolTip("Show/hide warning (75%) and critical (90%) lines")
        self._thresholds_cb.stateChanged.connect(self._toggle_threshold_lines)
        toolbar2.addWidget(self._thresholds_cb)

        self._rolling_avg_cb = QCheckBox("Rolling Avg")
        self._rolling_avg_cb.setToolTip("Overlay a smoothed rolling average curve (12-sample window)")
        self._rolling_avg_cb.setChecked(self._ui_state.get("show_rolling_avg", False))
        self._rolling_avg_cb.stateChanged.connect(lambda _: self.update_timeline())
        toolbar2.addWidget(self._rolling_avg_cb)

        toolbar2.addSpacing(16)

        # Overlay mode
        self._overlay_cb = QCheckBox("Overlay Mode")
        self._overlay_cb.setToolTip("Overlay all metrics on a single normalized chart")
        self._overlay_cb.setChecked(False)
        self._overlay_cb.stateChanged.connect(self._toggle_overlay_mode)
        toolbar2.addWidget(self._overlay_cb)

        layout.addLayout(toolbar2)

        # 4 stacked pyqtgraph plots in a GraphicsLayoutWidget
        p = get_palette(_current_theme)
        self._chart_widget = pg.GraphicsLayoutWidget()
        self._chart_widget.setBackground(p["chart_bg"])

        # Add spacing between the stacked rows for visual separation
        self._chart_widget.ci.layout.setSpacing(14)
        self._chart_widget.ci.setContentsMargins(4, 4, 4, 4)

        chart_names = ["CPU Usage", "RAM Usage", "Disk Usage", "GPU Usage"]
        chart_keys = ["cpu", "ram", "disk", "gpu"]
        chart_colors = [p["card_cpu"], p["card_ram"], p["card_disk"], p["card_gpu"]]
        self._timeline_plots = []
        self._timeline_curves = []
        self._timeline_fills = []     # gradient fill items under curves
        self._timeline_scatters = []
        self._timeline_crosshair_v = []
        self._timeline_crosshair_h = []
        self._timeline_rolling_curves = []  # rolling average overlay
        self._timeline_color_list = chart_colors  # store for hover colour-coding
        self._timeline_warn_lines = []    # warning threshold lines
        self._timeline_crit_lines = []    # critical threshold lines

        for i, (name, key, color) in enumerate(zip(chart_names, chart_keys, chart_colors)):
            if i > 0:
                self._chart_widget.nextRow()
            axis = pg.DateAxisItem(orientation="bottom")
            plot = self._chart_widget.addPlot(row=i, col=0, axisItems={"bottom": axis})

            # ── Title on the plot ──
            plot.setTitle(name, color=p["text_dim"], size="9pt")

            # ── Y-axis ──
            plot.setLabel("left", "%")
            plot.showGrid(x=True, y=True, alpha=0.22)
            plot.setYRange(0, 100)
            plot.setMouseEnabled(x=True, y=False)
            left_ax = plot.getAxis("left")
            left_ax.setPen(pg.mkPen(p["chart_grid"]))
            left_ax.setTextPen(pg.mkPen(p["text_dim"]))
            left_ax.setWidth(38)
            left_ax.setTicks([
                [(v, f"{v}%") for v in (0, 25, 50, 75, 100)],  # major — with % units
            ])
            bottom_ax = plot.getAxis("bottom")
            bottom_ax.setPen(pg.mkPen(p["chart_grid"]))
            bottom_ax.setTextPen(pg.mkPen(p["text_dim"]))
            # Hide x-axis labels on all but the last chart
            if i < 3:
                bottom_ax.setStyle(showValues=False)
                bottom_ax.setLabel("")

            # ── 50 % anchor line (slightly brighter than grid) ──
            anchor_pen = pg.mkPen(QColor(p["chart_grid"]), width=1, style=Qt.DashLine)
            anchor50 = pg.InfiniteLine(pos=50, angle=0, movable=False, pen=anchor_pen)
            plot.addItem(anchor50)

            # ── Data curve with gradient fill ──
            fill_color = QColor(color)
            fill_color.setAlpha(35)
            curve = plot.plot(
                pen=pg.mkPen(color, width=3),
                fillLevel=0,
                fillBrush=pg.mkBrush(fill_color),
            )
            self._timeline_fills.append(fill_color)

            # ── Anomaly scatter ──
            scatter = pg.ScatterPlotItem(size=12, symbol="d",
                                         brush=pg.mkBrush(255, 80, 80, 220))
            plot.addItem(scatter)

            # ── Threshold lines (warning @ 75 %, critical @ 90 %) ──
            warn_color = QColor(p["yellow"])
            warn_color.setAlpha(100)
            crit_color = QColor(p["red"])
            crit_color.setAlpha(100)
            warn_pen = pg.mkPen(warn_color, width=1, style=Qt.DashDotLine)
            crit_pen = pg.mkPen(crit_color, width=1, style=Qt.DashDotLine)
            warn_line = pg.InfiniteLine(
                pos=75, angle=0, movable=False, pen=warn_pen,
                label="  warning 75 %",
                labelOpts={"color": QColor(p["yellow"]), "position": 0.96,
                           "movable": False, "fill": pg.mkBrush(QColor(p["bg_base"]))},
            )
            crit_line = pg.InfiniteLine(
                pos=90, angle=0, movable=False, pen=crit_pen,
                label="  critical 90 %",
                labelOpts={"color": QColor(p["red"]), "position": 0.96,
                           "movable": False, "fill": pg.mkBrush(QColor(p["bg_base"]))},
            )
            plot.addItem(warn_line)
            plot.addItem(crit_line)
            self._timeline_warn_lines.append(warn_line)
            self._timeline_crit_lines.append(crit_line)

            # ── Crosshair ──
            cv = pg.InfiniteLine(angle=90, movable=False,
                                 pen=pg.mkPen(p["text_muted"], width=1, style=Qt.DotLine))
            ch = pg.InfiniteLine(angle=0, movable=False,
                                 pen=pg.mkPen(p["text_muted"], width=1, style=Qt.DotLine))
            plot.addItem(cv, ignoreBounds=True)
            plot.addItem(ch, ignoreBounds=True)

            self._timeline_plots.append(plot)
            self._timeline_curves.append(curve)
            self._timeline_scatters.append(scatter)
            self._timeline_crosshair_v.append(cv)
            self._timeline_crosshair_h.append(ch)

            # Rolling average overlay curve (dashed, same colour, thinner)
            roll_pen = pg.mkPen(QColor(color), width=2, style=Qt.DashLine)
            roll_curve = plot.plot(pen=roll_pen)
            roll_curve.setVisible(False)
            self._timeline_rolling_curves.append(roll_curve)

        # Link x-axes of all plots to the first one
        for plot in self._timeline_plots[1:]:
            plot.setXLink(self._timeline_plots[0])

        # ── Overlay plot (hidden by default, single combined chart) ──
        self._overlay_widget = pg.GraphicsLayoutWidget()
        self._overlay_widget.setBackground(p["chart_bg"])
        self._overlay_widget.ci.setContentsMargins(4, 4, 4, 4)
        overlay_axis = pg.DateAxisItem(orientation="bottom")
        self._overlay_plot = self._overlay_widget.addPlot(row=0, col=0, axisItems={"bottom": overlay_axis})
        self._overlay_plot.setTitle("Multi-Metric Overlay (Normalized 0–100%)", color=p["text_dim"], size="9pt")
        self._overlay_plot.setLabel("left", "%")
        self._overlay_plot.showGrid(x=True, y=True, alpha=0.22)
        self._overlay_plot.setYRange(0, 100)
        self._overlay_plot.setMouseEnabled(x=True, y=False)
        ol_left = self._overlay_plot.getAxis("left")
        ol_left.setPen(pg.mkPen(p["chart_grid"]))
        ol_left.setTextPen(pg.mkPen(p["text_dim"]))
        ol_left.setWidth(38)
        ol_bottom = self._overlay_plot.getAxis("bottom")
        ol_bottom.setPen(pg.mkPen(p["chart_grid"]))
        ol_bottom.setTextPen(pg.mkPen(p["text_dim"]))

        self._overlay_curves = {}
        overlay_labels = ["CPU", "RAM", "Disk", "GPU"]
        for i, (lbl, color) in enumerate(zip(overlay_labels, chart_colors)):
            crv = self._overlay_plot.plot(pen=pg.mkPen(color, width=2), name=lbl)
            self._overlay_curves[lbl.lower()] = crv
        self._overlay_plot.addLegend(offset=(10, 10), labelTextColor=p["text"])

        self._overlay_widget.setVisible(False)
        layout.addWidget(self._overlay_widget)

        # Apply initial visibility from UI state
        self._apply_timeline_visibility()

        # Hover tooltip (HTML-formatted with colour-coded values)
        tooltip_bg = QColor(p["bg_surface_2"])
        tooltip_bg.setAlpha(220)
        self._hover_label = pg.TextItem(
            html="", anchor=(0, 1),
            fill=pg.mkBrush(tooltip_bg),
            border=pg.mkPen(p["border"], width=1),
        )
        self._hover_label.setFont(_mono_font(9))
        self._timeline_plots[0].addItem(self._hover_label)
        self._hover_label.setVisible(False)
        self._hover_label.setZValue(1000)

        # Mouse tracking via scene
        self._plot_proxy = pg.SignalProxy(
            self._chart_widget.scene().sigMouseMoved,
            rateLimit=30, slot=self._on_chart_mouse_moved)
        self._chart_widget.scene().sigMouseClicked.connect(self._on_chart_clicked)

        layout.addWidget(self._chart_widget)
        timeline_widget.setLayout(layout)
        self.tab_widget.addTab(timeline_widget, "Timeline")

        # Store timeline data for hover lookups
        self._timeline_timestamps: List[float] = []
        self._timeline_cpu: List[float] = []
        self._timeline_ram: List[float] = []
        self._timeline_disk: List[float] = []
        self._timeline_gpu: List[float] = []

        self.update_timeline()

    def _on_timeline_window_changed(self, idx: int):
        mapping = {0: 15, 1: 60, 2: 360, 3: 1440}
        self._timeline_minutes = mapping.get(idx, 60)
        self.update_timeline()

    def _reset_timeline_zoom(self):
        """Reset all plot zoom/pan to show the full data range."""
        for plot in self._timeline_plots:
            plot.enableAutoRange()
        self.update_timeline()

    def _zoom_in(self):
        """Zoom in on the x-axis (halve the visible range)."""
        for plot in self._timeline_plots:
            vb = plot.vb
            (xmin, xmax), _ = vb.viewRange()
            mid = (xmin + xmax) / 2
            span = (xmax - xmin) / 4
            vb.setXRange(mid - span, mid + span, padding=0)

    def _zoom_out(self):
        """Zoom out on the x-axis (double the visible range)."""
        for plot in self._timeline_plots:
            vb = plot.vb
            (xmin, xmax), _ = vb.viewRange()
            mid = (xmin + xmax) / 2
            span = (xmax - xmin)
            vb.setXRange(mid - span, mid + span, padding=0)

    def _toggle_anomaly_markers(self, state):
        """Show/hide anomaly scatter markers on all charts."""
        visible = bool(state)
        self._ui_state["show_anomaly_markers"] = visible
        for scatter in self._timeline_scatters:
            scatter.setVisible(visible)

    def _toggle_threshold_lines(self, state):
        """Show/hide warning & critical threshold lines."""
        visible = bool(state)
        self._ui_state["show_threshold_lines"] = visible
        for line in self._timeline_warn_lines + self._timeline_crit_lines:
            line.setVisible(visible)

    def _toggle_overlay_mode(self, state):
        """Switch between stacked plots and single overlay chart."""
        overlay = bool(state)
        self._ui_state["overlay_mode"] = overlay
        self._chart_widget.setVisible(not overlay)
        self._overlay_widget.setVisible(overlay)
        if overlay:
            self._update_overlay_chart()

    def _update_overlay_chart(self):
        """Refresh the overlay chart with current timeline data."""
        if not self._timeline_timestamps:
            return
        ts = np.array(self._timeline_timestamps)
        for key, data in [("cpu", self._timeline_cpu), ("ram", self._timeline_ram),
                          ("disk", self._timeline_disk), ("gpu", self._timeline_gpu)]:
            arr = np.array(data)
            if len(arr) > 0 and key in self._overlay_curves:
                self._overlay_curves[key].setData(ts, arr)

    def _snap_to_next_anomaly(self):
        """Scroll the timeline to center on the next anomaly marker."""
        if not hasattr(self, "_anomaly_data") or not self._anomaly_data:
            return
        # Current view center
        (xmin, xmax), _ = self._timeline_plots[0].vb.viewRange()
        center = (xmin + xmax) / 2
        half_span = (xmax - xmin) / 2

        # Find anomaly timestamps after center
        candidates = []
        for a in self._anomaly_data:
            try:
                at = datetime.fromisoformat(a["timestamp"]).timestamp()
                if at > center + 1:  # slightly ahead
                    candidates.append(at)
            except Exception:
                continue

        if not candidates:
            # Wrap around — pick the earliest anomaly
            for a in self._anomaly_data:
                try:
                    at = datetime.fromisoformat(a["timestamp"]).timestamp()
                    candidates.append(at)
                except Exception:
                    continue
            if not candidates:
                return

        target = min(candidates)
        for plot in self._timeline_plots:
            plot.vb.setXRange(target - half_span, target + half_span, padding=0)

    def _apply_timeline_visibility(self):
        """Apply current _ui_state to timeline chart items."""
        show_markers = self._ui_state.get("show_anomaly_markers", True)
        show_thresh = self._ui_state.get("show_threshold_lines", True)

        for scatter in self._timeline_scatters:
            scatter.setVisible(show_markers)
        for line in self._timeline_warn_lines + self._timeline_crit_lines:
            line.setVisible(show_thresh)

        # Sync checkboxes if they exist
        if hasattr(self, "_markers_cb"):
            self._markers_cb.setChecked(show_markers)
        if hasattr(self, "_thresholds_cb"):
            self._thresholds_cb.setChecked(show_thresh)
        if hasattr(self, "_rolling_avg_cb"):
            self._rolling_avg_cb.setChecked(self._ui_state.get("show_rolling_avg", False))

    def update_timeline(self):
        if not self.database_manager:
            return

        samples = self._timeline_minutes * 12
        try:
            rows = self.database_manager.get_recent_metrics(limit=samples)
        except Exception:
            rows = []

        if not rows:
            for curve in self._timeline_curves:
                curve.setData([], [])
            for scatter in self._timeline_scatters:
                scatter.setData([], [])
            return

        ts_list, cpu, ram, disk, gpu = [], [], [], [], []
        have_gpu = False
        for r in rows:
            try:
                t = datetime.fromisoformat(r["timestamp"]).timestamp()
            except Exception:
                continue
            ts_list.append(t)
            cpu.append(r.get("cpu_percent", 0) or 0)
            ram.append(r.get("ram_percent", 0) or 0)
            disk.append(r.get("disk_percent", 0) or 0)
            gp = r.get("gpu_percent")
            if gp is not None:
                have_gpu = True
            gpu.append(gp if gp is not None else float("nan"))

        self._timeline_timestamps = ts_list
        self._timeline_cpu = cpu
        self._timeline_ram = ram
        self._timeline_disk = disk
        self._timeline_gpu = gpu

        # Update time range label
        if ts_list:
            t_start = datetime.fromtimestamp(ts_list[0])
            t_end = datetime.fromtimestamp(ts_list[-1])
            self._timeline_range_label.setText(
                f"Viewing: {t_start.strftime('%d %b %H:%M')} — {t_end.strftime('%d %b %H:%M')}"
            )

        ts_arr = np.array(ts_list)
        data_arrays = [np.array(cpu), np.array(ram), np.array(disk)]
        if have_gpu:
            data_arrays.append(np.array(gpu))
        else:
            data_arrays.append(np.array([]))

        for i, arr in enumerate(data_arrays):
            if len(arr) > 0:
                self._timeline_curves[i].setData(ts_arr, arr)
            else:
                self._timeline_curves[i].setData([], [])

        # Rolling average overlay
        show_rolling = self._rolling_avg_cb.isChecked()
        rolling_window = 12  # 12 samples ≈ 1 minute at 5s interval
        for i, arr in enumerate(data_arrays):
            rc = self._timeline_rolling_curves[i]
            if show_rolling and len(arr) >= rolling_window:
                kernel = np.ones(rolling_window) / rolling_window
                # Use 'valid' mode and pad front with NaN
                smoothed = np.convolve(arr, kernel, mode="same")
                # Edge handling: set first/last window/2 to NaN
                half = rolling_window // 2
                smoothed[:half] = np.nan
                smoothed[-half:] = np.nan
                rc.setData(ts_arr, smoothed)
                rc.setVisible(True)
            else:
                rc.setData([], [])
                rc.setVisible(False)

        # Update graph titles with current (latest) values
        p = get_palette(_current_theme)
        chart_names = ["CPU Usage", "RAM Usage", "Disk Usage", "GPU Usage"]
        latest_vals = [
            cpu[-1] if cpu else 0,
            ram[-1] if ram else 0,
            disk[-1] if disk else 0,
            gpu[-1] if gpu and not math.isnan(gpu[-1]) else 0,
        ]
        trend_chars = []
        for vals in [cpu, ram, disk, gpu]:
            if len(vals) >= 2 and not (math.isnan(vals[-1]) or math.isnan(vals[-2])):
                d = vals[-1] - vals[-2]
                trend_chars.append("↑" if d > 1 else ("↓" if d < -1 else "→"))
            else:
                trend_chars.append("→")
        for i, plot in enumerate(self._timeline_plots):
            title_html = (
                f'<span style="color:{p["text_dim"]}; font-size:9pt;">'
                f'{chart_names[i]}  '
                f'<span style="color:{self._timeline_color_list[i]}; font-weight:bold;">'
                f'{latest_vals[i]:.1f}%</span> {trend_chars[i]}</span>'
            )
            plot.setTitle(title_html)

        # Show "No GPU data" overlay when GPU is absent
        if not have_gpu:
            self._timeline_plots[3].setTitle(
                f'<span style="color:{p["text_muted"]}; font-size:9pt;">'
                f'GPU Usage  <span style="font-style:italic;">no data</span></span>'
            )

        # Anomaly overlay on all charts
        try:
            start_iso = datetime.fromtimestamp(ts_list[0]).isoformat()
            end_iso = datetime.fromtimestamp(ts_list[-1]).isoformat()
            anomalies = self.database_manager.get_anomalies_in_range(start_iso, end_iso)

            if anomalies:
                anom_ts = []
                anom_brushes = []
                anom_pens = []
                anom_symbols = []
                sev_colors = {"High": p["red"], "Medium": p["orange"], "Low": p["yellow"]}
                sev_symbols = {"High": "t", "Medium": "d", "Low": "o"}
                for a in anomalies:
                    try:
                        at = datetime.fromisoformat(a["timestamp"]).timestamp()
                    except Exception:
                        continue
                    anom_ts.append(at)
                    sev = a.get("severity", "Low")
                    color = QColor(sev_colors.get(sev, p["red"]))
                    # Brighter fill for visibility
                    bright = QColor(color)
                    bright.setAlpha(240)
                    anom_brushes.append(pg.mkBrush(bright))
                    # Outer glow ring
                    glow = QColor(color)
                    glow.setAlpha(160)
                    anom_pens.append(pg.mkPen(glow, width=2.5))
                    anom_symbols.append(sev_symbols.get(sev, "o"))

                for scatter in self._timeline_scatters:
                    scatter.setData(
                        anom_ts, [93] * len(anom_ts),
                        brush=anom_brushes, pen=anom_pens,
                        size=14, symbol=anom_symbols,
                    )
                self._anomaly_data = anomalies
            else:
                for scatter in self._timeline_scatters:
                    scatter.setData([], [])
                self._anomaly_data = []
        except Exception:
            for scatter in self._timeline_scatters:
                scatter.setData([], [])
            self._anomaly_data = []

        # Update overlay chart if active
        if self._ui_state.get("overlay_mode"):
            self._update_overlay_chart()

    def _on_chart_mouse_moved(self, evt):
        pos = evt[0]
        # Find which plot the mouse is over
        active_plot = None
        for plot in self._timeline_plots:
            vb = plot.vb
            if vb.sceneBoundingRect().contains(pos):
                active_plot = plot
                break

        if active_plot is None:
            self._hover_label.setVisible(False)
            # Reset all curve opacities when mouse leaves
            for crv in self._timeline_curves:
                crv.setOpacity(1.0)
            for ch in self._timeline_crosshair_h:
                ch.setVisible(False)
            return

        mouse_point = active_plot.vb.mapSceneToView(pos)
        x = mouse_point.x()
        y = mouse_point.y()

        # Update crosshairs — sync vertical line across ALL plots
        for j, (cv, ch) in enumerate(zip(self._timeline_crosshair_v, self._timeline_crosshair_h)):
            cv.setPos(x)
            # Only set horizontal crosshair on the active plot, hide on others
            if j == self._timeline_plots.index(active_plot):
                ch.setPos(y)
                ch.setVisible(True)
            else:
                ch.setVisible(False)

        # Subtle dim on inactive graphs
        idx_active = self._timeline_plots.index(active_plot)
        for j, crv in enumerate(self._timeline_curves):
            pen = crv.opts.get("pen", None)
            if pen is not None:
                crv.setOpacity(1.0 if j == idx_active else 0.55)

        # Find nearest data point
        if not self._timeline_timestamps:
            self._hover_label.setVisible(False)
            return

        idx = int(np.searchsorted(self._timeline_timestamps, x))
        idx = max(0, min(idx, len(self._timeline_timestamps) - 1))

        t = datetime.fromtimestamp(self._timeline_timestamps[idx])
        cpu_v = self._timeline_cpu[idx] if idx < len(self._timeline_cpu) else 0
        ram_v = self._timeline_ram[idx] if idx < len(self._timeline_ram) else 0
        disk_v = self._timeline_disk[idx] if idx < len(self._timeline_disk) else 0
        gpu_v = self._timeline_gpu[idx] if idx < len(self._timeline_gpu) else 0

        # Colour-coded HTML tooltip
        p = get_palette(_current_theme)
        ts_str = t.strftime("%H:%M:%S")
        html = (
            f'<div style="padding:4px 6px; line-height:1.5;">'
            f'<span style="color:{p["text"]}; font-weight:bold;">{ts_str}</span><br/>'
            f'<span style="color:{p["card_cpu"]};">CPU&nbsp; {cpu_v:.1f}%</span><br/>'
            f'<span style="color:{p["card_ram"]};">RAM&nbsp; {ram_v:.1f}%</span><br/>'
            f'<span style="color:{p["card_disk"]};">Disk&nbsp;{disk_v:.1f}%</span><br/>'
            f'<span style="color:{p["card_gpu"]};">GPU&nbsp; {gpu_v:.1f}%</span>'
            f'</div>'
        )
        self._hover_label.setHtml(html)

        # Move the hover label into the active plot so it stays visible
        # regardless of which chart the user is hovering over.
        current_parent = self._hover_label.parentItem()
        if current_parent is not active_plot:
            if current_parent is not None:
                current_parent.removeItem(self._hover_label)
            active_plot.addItem(self._hover_label)
            self._hover_label.setZValue(1000)

        view_point = active_plot.vb.mapSceneToView(pos)
        self._hover_label.setPos(view_point.x(), view_point.y())
        self._hover_label.setVisible(True)

    def _on_chart_clicked(self, evt):
        if evt.button() != Qt.LeftButton:
            return
        pos = evt.scenePos()
        # Find which plot was clicked
        active_plot = None
        for plot in self._timeline_plots:
            if plot.vb.sceneBoundingRect().contains(pos):
                active_plot = plot
                break
        if active_plot is None:
            return
        mouse_point = active_plot.vb.mapSceneToView(pos)
        ts = mouse_point.x()

        try:
            click_time = datetime.fromtimestamp(ts)
        except Exception:
            return

        self._show_time_travel(click_time)

        # If near an anomaly, select it in Insights
        if hasattr(self, "_anomaly_data") and self._anomaly_data:
            best_a = None
            best_d = float("inf")
            for a in self._anomaly_data:
                try:
                    at = datetime.fromisoformat(a["timestamp"])
                    d = abs((at - click_time).total_seconds())
                    if d < best_d:
                        best_d = d
                        best_a = a
                except Exception:
                    continue
            if best_a and best_d < 60:
                self.tab_widget.setCurrentIndex(2)
                self._select_anomaly_in_list(best_a)

    def _show_time_travel(self, target_time: datetime):
        if not self.database_manager:
            return
        try:
            ts_str = target_time.isoformat()
            metrics = self.database_manager.get_metrics_by_timestamp(ts_str)
        except Exception:
            metrics = None

        if not metrics:
            try:
                rows = self.database_manager.get_recent_metrics(limit=5000)
                best, best_d = None, float("inf")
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
            return

        ts_display = target_time.strftime("%d %b %Y \u2014 %H:%M:%S")
        cpu = metrics.get("cpu_percent", 0)
        ram = metrics.get("ram_percent", 0)
        disk_val = metrics.get("disk_percent", 0)
        gpu = metrics.get("gpu_percent")
        procs = metrics.get("process_count", 0)
        top_proc = metrics.get("top_process_name", "N/A")
        top_mem = metrics.get("top_process_memory_mb")

        lines = [
            f"\u23f1 Time-Travel Snapshot: {ts_display}", "",
            f"CPU:       {cpu:.1f}%",
            f"RAM:       {ram:.1f}%",
            f"Disk:      {disk_val:.1f}%",
            f"GPU:       {gpu:.1f}%" if gpu is not None else "GPU:       N/A",
            f"Processes: {procs}",
            f"Top:       {top_proc}" + (f" ({top_mem:.0f} MB)" if top_mem else ""),
        ]

        try:
            nearby_start = (target_time - timedelta(seconds=10)).isoformat()
            nearby_end = (target_time + timedelta(seconds=10)).isoformat()
            nearby_anomalies = self.database_manager.get_anomalies_in_range(nearby_start, nearby_end)
            if nearby_anomalies:
                a = nearby_anomalies[0]
                lines += ["", f"\u26a0 Anomaly: {a.get('severity', '?')} (score {a.get('anomaly_score', 0):.3f})"]
                desc = a.get("description", "")
                if desc:
                    lines.append(f"  {desc[:100]}")
        except Exception:
            pass

        QMessageBox.information(self, "Time-Travel Snapshot", "\n".join(lines))

    def _select_anomaly_in_list(self, anomaly: Dict):
        ts = anomaly.get("timestamp", "")
        for i in range(self.anomaly_list.count()):
            item = self.anomaly_list.item(i)
            data = item.data(Qt.UserRole)
            if data and data.get("timestamp") == ts:
                self.anomaly_list.setCurrentItem(item)
                self.on_anomaly_selected(item)
                return

    # ══════════════════════════════════════════════════════════════════════
    # Insights Tab
    # ══════════════════════════════════════════════════════════════════════

    def create_insights_tab(self):
        insights_widget = QWidget()
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(12, 12, 12, 8)
        self._insights_main_layout = main_layout

        splitter = QSplitter(Qt.Horizontal)
        self._insights_splitter = splitter

        # ── Left panel: incident banner + anomaly list ──
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)
        self._insights_left_layout = left_layout

        left_header = QLabel("Detected Anomalies")
        left_header.setProperty("class", "section-header")
        left_layout.addWidget(left_header)

        # ── Filter bar ──
        filter_bar = QHBoxLayout()
        filter_bar.setSpacing(8)

        filter_label = QLabel("Filter:")
        filter_label.setProperty("class", "subtitle")
        filter_bar.addWidget(filter_label)

        self._severity_filter = QComboBox()
        self._severity_filter.addItems(["All Severities", "High", "Medium", "Low"])
        self._severity_filter.setMinimumWidth(130)
        self._severity_filter.currentIndexChanged.connect(self._on_severity_filter_changed)
        filter_bar.addWidget(self._severity_filter)

        filter_bar.addStretch()

        # Severity legend
        p = get_palette(_current_theme)
        self._insights_sev_chips = []
        for sev_name, sev_color in [("High", p["red"]), ("Medium", p["orange"]), ("Low", p["yellow"])]:
            dot = QLabel(f"<span style='color:{sev_color};'>\u25cf</span> {sev_name}")
            dot.setStyleSheet("font-size: 8.5pt;")
            dot.setProperty("sev_name", sev_name)
            filter_bar.addWidget(dot)
            self._insights_sev_chips.append(dot)

        left_layout.addLayout(filter_bar)

        self.incident_summary_label = QLabel("")
        self.incident_summary_label.setWordWrap(True)
        self.incident_summary_label.setProperty("class", "incident-banner")
        self.incident_summary_label.setVisible(False)
        left_layout.addWidget(self.incident_summary_label)

        self.anomaly_list = QListWidget()
        self.anomaly_list.setMinimumWidth(340)
        self.anomaly_list.setItemDelegate(_AnomalyDelegate())
        left_layout.addWidget(self.anomaly_list)

        left_panel.setLayout(left_layout)
        splitter.addWidget(left_panel)

        # ── Right panel: detail cards in scroll area ──
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        detail_widget = QWidget()
        detail_layout = QVBoxLayout()
        detail_layout.setAlignment(Qt.AlignTop)
        detail_layout.setSpacing(12)
        detail_layout.setContentsMargins(6, 0, 0, 0)
        self._insights_detail_layout = detail_layout

        # ── Card: Anomaly Overview ──
        overview_card = QFrame()
        overview_card.setProperty("class", "card")
        overview_card.setGraphicsEffect(_shadow(blur=14, dy=3, alpha=30))
        ov_layout = QVBoxLayout()
        ov_layout.setSpacing(6)
        ov_layout.setContentsMargins(14, 12, 14, 12)

        ov_header = QLabel("Anomaly Overview")
        ov_header.setProperty("class", "section-header")
        ov_layout.addWidget(ov_header)

        self.detail_timestamp = QLabel("Select an anomaly to view detailed analysis")
        self.detail_timestamp.setProperty("class", "subtitle")
        ov_layout.addWidget(self.detail_timestamp)

        # Severity + Score row
        sev_score_row = QHBoxLayout()
        self.detail_severity = QLabel("Severity: —")
        self.detail_severity.setStyleSheet("font-size: 10pt; font-weight: bold;")
        self.detail_score = QLabel("Score: —")
        self.detail_score.setStyleSheet("font-size: 10pt;")
        # Score explanation tooltip
        self.detail_score.setToolTip(
            "Anomaly Score Breakdown:\n"
            "  \u2022 Isolation Forest: 40%\n"
            "  \u2022 Z-score aggregate: 25%\n"
            "  \u2022 Trend/predictive risk: 15%\n"
            "  \u2022 Context-aware model: 20%\n\n"
            "Score \u2265 0.62 \u2192 High severity\n"
            "Score \u2265 0.45 \u2192 Medium severity\n"
            "Score < 0.45 \u2192 Low severity"
        )
        self.detail_score.setCursor(Qt.WhatsThisCursor)
        sev_score_row.addWidget(self.detail_severity)
        sev_score_row.addStretch()
        sev_score_row.addWidget(self.detail_score)
        ov_layout.addLayout(sev_score_row)

        self.detail_description = QLabel("")
        self.detail_description.setWordWrap(True)
        self.detail_description.setProperty("class", "description")
        ov_layout.addWidget(self.detail_description)

        overview_card.setLayout(ov_layout)
        detail_layout.addWidget(overview_card)

        # ── Card: System Metrics at Event Time ──
        metrics_card = QFrame()
        metrics_card.setProperty("class", "card")
        metrics_card.setGraphicsEffect(_shadow(blur=14, dy=3, alpha=30))
        mc_layout = QVBoxLayout()
        mc_layout.setSpacing(4)
        mc_layout.setContentsMargins(14, 12, 14, 12)

        mc_header = QLabel("System Metrics at Event Time")
        mc_header.setProperty("class", "section-header")
        mc_layout.addWidget(mc_header)

        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(6)
        self.detail_cpu = QLabel("CPU: N/A")
        self.detail_ram = QLabel("RAM: N/A")
        self.detail_disk = QLabel("Disk: N/A")
        self.detail_gpu = QLabel("GPU: N/A")
        self.detail_process_count = QLabel("Processes: N/A")
        self.detail_top_process = QLabel("Top Process: N/A")
        metrics_grid.addWidget(self.detail_cpu, 0, 0)
        metrics_grid.addWidget(self.detail_ram, 0, 1)
        metrics_grid.addWidget(self.detail_disk, 1, 0)
        metrics_grid.addWidget(self.detail_gpu, 1, 1)
        metrics_grid.addWidget(self.detail_process_count, 2, 0)
        metrics_grid.addWidget(self.detail_top_process, 2, 1)
        mc_layout.addLayout(metrics_grid)

        metrics_card.setLayout(mc_layout)
        detail_layout.addWidget(metrics_card)

        # ── Card: Root-Cause Analysis ──
        rc_card = QFrame()
        rc_card.setProperty("class", "card")
        rc_card.setGraphicsEffect(_shadow(blur=14, dy=3, alpha=30))
        rc_layout = QVBoxLayout()
        rc_layout.setSpacing(6)
        rc_layout.setContentsMargins(14, 12, 14, 12)

        self.detail_rootcause_header = QLabel("Root-Cause Contributors")
        self.detail_rootcause_header.setProperty("class", "section-header")
        rc_layout.addWidget(self.detail_rootcause_header)

        self.detail_rootcause = QLabel("Select an anomaly to analyze root cause.")
        self.detail_rootcause.setWordWrap(True)
        self.detail_rootcause.setFont(_mono_font(9))
        self.detail_rootcause.setStyleSheet("padding: 6px; background: transparent;")
        rc_layout.addWidget(self.detail_rootcause)

        rc_card.setLayout(rc_layout)
        detail_layout.addWidget(rc_card)

        # ── Card: Metric Trend Drill-Down ──
        trend_card = QFrame()
        trend_card.setProperty("class", "card")
        trend_card.setGraphicsEffect(_shadow(blur=14, dy=3, alpha=30))
        trend_layout = QVBoxLayout()
        trend_layout.setSpacing(4)
        trend_layout.setContentsMargins(14, 10, 14, 10)

        self._trend_header = QLabel("Metric Trend (leading up to anomaly)")
        self._trend_header.setProperty("class", "section-header")
        trend_layout.addWidget(self._trend_header)

        self._trend_chart = pg.PlotWidget()
        self._trend_chart.setBackground(get_palette(_current_theme)["chart_bg"])
        self._trend_chart.setFixedHeight(140)
        self._trend_chart.showGrid(x=True, y=True, alpha=0.15)
        self._trend_chart.setLabel("left", "%")
        self._trend_chart.setMouseEnabled(x=False, y=False)
        self._trend_chart.hideButtons()
        self._trend_curve = self._trend_chart.plot(pen=pg.mkPen("#4fc3f7", width=2))
        self._trend_anomaly_vline = pg.InfiniteLine(
            angle=90, movable=False,
            pen=pg.mkPen("#ef5350", width=2, style=Qt.DashLine),
            label="anomaly",
            labelOpts={"color": QColor("#ef5350"), "position": 0.9},
        )
        self._trend_chart.addItem(self._trend_anomaly_vline)
        self._trend_anomaly_vline.setVisible(False)
        trend_layout.addWidget(self._trend_chart)

        self._trend_info_label = QLabel("")
        self._trend_info_label.setWordWrap(True)
        self._trend_info_label.setStyleSheet("font-size: 9pt; padding: 2px;")
        trend_layout.addWidget(self._trend_info_label)

        trend_card.setLayout(trend_layout)
        trend_card.setVisible(False)
        self._trend_card = trend_card
        detail_layout.addWidget(trend_card)

        # ── Card: Predictive Forecasts ──
        fc_card = QFrame()
        fc_card.setProperty("class", "card")
        fc_card.setGraphicsEffect(_shadow(blur=14, dy=3, alpha=30))
        fc_layout = QVBoxLayout()
        fc_layout.setSpacing(6)
        fc_layout.setContentsMargins(14, 12, 14, 12)

        self.detail_forecast_header = QLabel("Predictive Forecasts")
        self.detail_forecast_header.setProperty("class", "section-header")
        fc_layout.addWidget(self.detail_forecast_header)

        self.detail_forecast = QLabel("N/A")
        self.detail_forecast.setWordWrap(True)
        fc_layout.addWidget(self.detail_forecast)

        fc_card.setLayout(fc_layout)
        detail_layout.addWidget(fc_card)

        # ── Card: Process Anomalies ──
        pa_card = QFrame()
        pa_card.setProperty("class", "card")
        pa_card.setGraphicsEffect(_shadow(blur=14, dy=3, alpha=30))
        pa_layout = QVBoxLayout()
        pa_layout.setSpacing(6)
        pa_layout.setContentsMargins(14, 12, 14, 12)

        self.detail_proc_header = QLabel("Process Anomalies")
        self.detail_proc_header.setProperty("class", "section-header")
        pa_layout.addWidget(self.detail_proc_header)

        self.detail_proc_anomalies = QLabel("N/A")
        self.detail_proc_anomalies.setWordWrap(True)
        pa_layout.addWidget(self.detail_proc_anomalies)

        pa_card.setLayout(pa_layout)
        detail_layout.addWidget(pa_card)

        # ── Card: Suggested Actions ──
        sa_card = QFrame()
        sa_card.setProperty("class", "card")
        sa_card.setGraphicsEffect(_shadow(blur=14, dy=3, alpha=30))
        sa_layout = QVBoxLayout()
        sa_layout.setSpacing(6)
        sa_layout.setContentsMargins(14, 12, 14, 12)

        self.detail_actions_header = QLabel("Suggested Actions")
        self.detail_actions_header.setProperty("class", "section-header")
        sa_layout.addWidget(self.detail_actions_header)

        self.detail_suggested = QLabel("No actions required.")
        self.detail_suggested.setWordWrap(True)
        sa_layout.addWidget(self.detail_suggested)

        sa_card.setLayout(sa_layout)
        detail_layout.addWidget(sa_card)

        # ── Quick action buttons ──
        action_bar = QHBoxLayout()
        action_bar.setSpacing(8)

        self._btn_acknowledge = QPushButton("\u2714  Acknowledge")
        self._btn_acknowledge.setProperty("class", "action-sm-accent")
        self._btn_acknowledge.setEnabled(False)
        self._btn_acknowledge.clicked.connect(self._on_acknowledge)
        action_bar.addWidget(self._btn_acknowledge)

        self._btn_snooze = QPushButton("\u23f0  Snooze 1h")
        self._btn_snooze.setProperty("class", "action-sm")
        self._btn_snooze.setEnabled(False)
        self._btn_snooze.clicked.connect(self._on_snooze)
        action_bar.addWidget(self._btn_snooze)

        self._btn_dismiss = QPushButton("\u2716  Dismiss")
        self._btn_dismiss.setProperty("class", "action-destructive")
        self._btn_dismiss.setEnabled(False)
        self._btn_dismiss.clicked.connect(self._on_dismiss)
        action_bar.addWidget(self._btn_dismiss)

        action_bar.addStretch()
        detail_layout.addLayout(action_bar)

        detail_layout.addStretch()
        detail_widget.setLayout(detail_layout)
        scroll.setWidget(detail_widget)
        splitter.addWidget(scroll)

        splitter.setSizes([360, 640])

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

        # Filter out dismissed anomalies
        anomalies = [a for a in anomalies if a.get("status", "active") != "dismissed"]

        # Apply severity filter
        active_filter = self._severity_filter.currentText() if hasattr(self, "_severity_filter") else "All Severities"
        if active_filter != "All Severities":
            anomalies = [a for a in anomalies if a.get("severity") == active_filter]

        # Incident correlation
        try:
            from analysis.incident_correlator import correlate_incidents
            incidents = correlate_incidents(anomalies, gap_seconds=120)
            multi = [inc for inc in incidents if inc["count"] > 1]
            if multi:
                lines = [f"\U0001f517 {len(multi)} incident(s) detected:"]
                for inc in multi[:5]:
                    lines.append(f"  \u2022 {inc['summary']}")
                self.incident_summary_label.setText("\n".join(lines))
                self.incident_summary_label.setVisible(True)
            else:
                self.incident_summary_label.setVisible(False)
        except Exception:
            self.incident_summary_label.setVisible(False)

        # Group by date and insert date separator headers
        p = get_palette(_current_theme)
        last_date = None
        for a in anomalies:
            ts = a.get("timestamp", "")
            try:
                dt = datetime.fromisoformat(ts)
                date_key = dt.strftime("%Y-%m-%d")
                date_display = dt.strftime("%A, %d %b %Y")
            except Exception:
                date_key = "unknown"
                date_display = "Unknown Date"

            if date_key != last_date:
                # Insert date separator
                sep_item = QListWidgetItem(f"  \u2500\u2500\u2500  {date_display}  \u2500\u2500\u2500")
                sep_item.setFlags(Qt.NoItemFlags)  # not selectable
                sep_item.setForeground(QColor(p["text_muted"]))
                sep_item.setFont(_ui_font(8, bold=True))
                sep_item.setSizeHint(QSize(0, 28))
                sep_item.setBackground(QColor(p["bg_surface_2"]))
                self.anomaly_list.addItem(sep_item)
                last_date = date_key

            item = QListWidgetItem()
            item.setData(Qt.UserRole, a)
            item.setSizeHint(QSize(0, 52))
            self.anomaly_list.addItem(item)

    def _on_severity_filter_changed(self, _idx: int):
        """Re-filter the anomaly list when severity combo changes."""
        self.refresh_anomaly_list()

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

        # Reset and enable action buttons
        self._btn_acknowledge.setText("\u2714  Acknowledge")
        self._btn_snooze.setText("\u23f0  Snooze 1h")
        self._btn_dismiss.setText("\u2716  Dismiss")
        self._btn_acknowledge.setEnabled(True)
        self._btn_snooze.setEnabled(True)
        self._btn_dismiss.setEnabled(True)
        self._selected_anomaly = a

        ts = a.get("timestamp")
        sev = a.get("severity")
        score = a.get("anomaly_score")
        desc = a.get("description", "")

        try:
            dt = datetime.fromisoformat(ts)
            ts_display = dt.strftime("%d %b %Y \u2014 %H:%M:%S")
        except Exception:
            ts_display = ts

        metrics = None
        try:
            if self.database_manager:
                metrics = self.database_manager.get_metrics_by_timestamp(ts)
        except Exception:
            metrics = None

        self.detail_timestamp.setText(f"\u23f0  {ts_display}")
        self.detail_severity.setText(f"Severity: {sev}")
        self.detail_score.setText(f"Score: {score:.4f}" if score is not None else "Score: N/A")

        if metrics:
            self.detail_cpu.setText(f"CPU: {metrics.get('cpu_percent', 'N/A'):.1f}%")
            self.detail_ram.setText(f"RAM: {metrics.get('ram_percent', 'N/A'):.1f}%")
            disk_v = metrics.get("disk_percent")
            self.detail_disk.setText(f"Disk: {disk_v:.1f}%" if disk_v is not None else "Disk: N/A")
            gpu_v = metrics.get("gpu_percent")
            self.detail_gpu.setText(f"GPU: {gpu_v:.1f}%" if gpu_v is not None else "GPU: N/A")
            self.detail_process_count.setText(f"Process Count: {metrics.get('process_count', 'N/A')}")
            top = metrics.get("top_process_name")
            top_mem = metrics.get("top_process_memory_mb")
            if top:
                mem_str = f" ({top_mem:.1f} MB)" if top_mem is not None else ""
                self.detail_top_process.setText(f"Top Process: {top}{mem_str}")
            else:
                self.detail_top_process.setText("Top Process: N/A")
        else:
            for lbl, default_text in [
                (self.detail_cpu, "CPU: N/A"), (self.detail_ram, "RAM: N/A"),
                (self.detail_disk, "Disk: N/A"), (self.detail_gpu, "GPU: N/A"),
                (self.detail_process_count, "Process Count: N/A"),
                (self.detail_top_process, "Top Process: N/A"),
            ]:
                lbl.setText(default_text)

        self._populate_summary(metrics, sev, desc)
        self._populate_root_cause(metrics)
        self._populate_forecasts()
        self._populate_process_anomalies()

    def _populate_summary(self, metrics: Optional[Dict], severity: str, description: str):
        if not metrics:
            self.detail_description.setText("Anomaly detected but metrics unavailable for this timestamp.")
            return
        parts = []
        cpu = metrics.get("cpu_percent", 0)
        ram = metrics.get("ram_percent", 0)
        disk_v = metrics.get("disk_percent", 0)
        gpu = metrics.get("gpu_percent")

        if cpu > UI_THRESHOLD_CRITICAL:
            parts.append(f"CPU at {cpu:.0f}% (critical)")
        elif cpu > UI_THRESHOLD_WARNING:
            parts.append(f"CPU elevated at {cpu:.0f}%")
        if ram > UI_THRESHOLD_CRITICAL:
            parts.append(f"RAM at {ram:.0f}% (critical)")
        elif ram > UI_THRESHOLD_WARNING + 5:
            parts.append(f"RAM elevated at {ram:.0f}%")
        if disk_v > UI_THRESHOLD_CRITICAL:
            parts.append(f"Disk at {disk_v:.0f}% (near full)")
        if gpu is not None and gpu > UI_THRESHOLD_CRITICAL:
            parts.append(f"GPU at {gpu:.0f}% (heavy load)")

        if parts:
            summary = f"{severity} severity anomaly: " + "; ".join(parts) + "."
        elif description:
            summary = f"{severity} severity: {description[:120]}"
        else:
            summary = f"{severity} severity anomaly detected \u2014 composite score elevated above threshold."
        self.detail_description.setText(summary)

    def _populate_root_cause(self, metrics: Optional[Dict]):
        if not metrics or not self.database_manager:
            self.detail_rootcause.setText("Insufficient data.")
            self.detail_suggested.setText("")
            self._trend_card.setVisible(False)
            return
        try:
            from analysis.root_cause import RootCauseAnalyzer
            analyzer = RootCauseAnalyzer()
            rows = self.database_manager.get_recent_metrics(limit=500)
            analyzer.compute_baseline(rows)
            z_list = analyzer.analyze_event(metrics)
            result = analyzer.interpret(
                z_list,
                db_manager=self.database_manager,
                previous_snapshot=self._prev_metrics,
            )

            contributors = result.get("contributors", [])
            history = result.get("history", {})
            p = get_palette(_current_theme)
            metric_colors = {
                "cpu_percent": p["card_cpu"], "ram_percent": p["card_ram"],
                "disk_percent": p["card_disk"], "gpu_percent": p["card_gpu"],
                "process_count": p["purple"],
            }

            if contributors:
                html_lines = [
                    "<div style='font-size:10pt; line-height:2.0;'>"
                    "<b>Contributors (ranked by impact):</b><br>"
                ]
                for c in contributors:
                    z = c.get("z", 0)
                    pct = c.get("contribution_pct", 0)
                    metric = c.get("metric", "?")
                    level = c.get("level", "")
                    bar_width = int(min(200, max(8, pct * 2)))
                    color = metric_colors.get(metric, p["accent"])
                    level_color = (p["red"] if "critical" in level.lower()
                                   else p["orange"] if "elevated" in level.lower()
                                   else p["green"])
                    display_name = metric.replace("_percent", "").replace("_count", "s").upper()
                    text_color = p["text"]
                    text_muted = p["text_muted"]
                    html_lines.append(
                        f"<div style='margin:3px 0;'>"
                        f"<span style='display:inline-block; min-width:90px; font-weight:bold; "
                        f"color:{color};'>{display_name}</span> "
                        f"<span style='display:inline-block; background:{color}; "
                        f"height:16px; width:{bar_width}px; border-radius:4px; "
                        f"vertical-align:middle;'></span> "
                        f"<span style='color:{text_color};'>{pct:.0f}%</span> "
                        f"<span style='color:{text_muted};'>(z={z:+.2f})</span> "
                        f"<span style='color:{level_color}; font-size:9pt;'>[{level}]</span>"
                        f"</div>"
                    )

                # Historical context
                if history:
                    html_lines.append("<br><b>Historical Context:</b><br>")
                    freq_24h = history.get("anomaly_frequency_24h", 0)
                    freq_7d = history.get("anomaly_frequency_7d", 0)
                    peak_hour = history.get("peak_hour")
                    dom_metric = history.get("dominant_metric", "")
                    dom_count = history.get("dominant_metric_recurrence", 0)

                    if freq_24h or freq_7d:
                        html_lines.append(
                            f"<span style='color:{text_muted};'>"
                            f"\u2022 {freq_24h} anomalies in 24h, {freq_7d} in 7 days</span><br>"
                        )
                    if peak_hour is not None:
                        html_lines.append(
                            f"<span style='color:{text_muted};'>"
                            f"\u2022 Most active hour: {peak_hour:02d}:00</span><br>"
                        )
                    if dom_metric and dom_count > 1:
                        dom_display = dom_metric.replace("_percent", "").upper()
                        html_lines.append(
                            f"<span style='color:{text_muted};'>"
                            f"\u2022 {dom_display} was top contributor in "
                            f"{dom_count} recent anomalies</span><br>"
                        )

                html_lines.append("</div>")
                self.detail_rootcause.setTextFormat(Qt.RichText)
                self.detail_rootcause.setText("".join(html_lines))

                # Populate metric trend drill-down for top contributor
                self._show_metric_trend(
                    contributors[0]["metric"], metrics, rows, p,
                )
            else:
                self.detail_rootcause.setTextFormat(Qt.PlainText)
                self.detail_rootcause.setText("No significant contributors found.")
                self._trend_card.setVisible(False)

            actions = result.get("actions", [])
            if actions:
                action_html = "<div style='font-size:10pt; line-height:1.8;'>"
                for i, a in enumerate(actions):
                    icon = "\U0001f534" if i == 0 else ("\U0001f7e0" if i == 1 else "\U0001f7e2")
                    action_html += f"{icon}  {a}<br>"
                action_html += "</div>"
                self.detail_suggested.setTextFormat(Qt.RichText)
                self.detail_suggested.setText(action_html)
            else:
                self.detail_suggested.setTextFormat(Qt.PlainText)
                self.detail_suggested.setText("No action required.")
        except Exception as exc:
            self.detail_rootcause.setTextFormat(Qt.PlainText)
            self.detail_rootcause.setText(f"Error: {exc}")
            self.detail_suggested.setText("")
            self._trend_card.setVisible(False)

    def _show_metric_trend(self, metric: str, event_metrics: Dict,
                            recent_rows: list, p: dict):
        """Show the 1-hour trend of the dominant metric leading to the anomaly."""
        try:
            # Get values for this metric over the last ~200 samples
            vals = []
            ts_list = []
            for r in recent_rows[-200:]:
                v = r.get(metric)
                if v is None:
                    continue
                try:
                    t = datetime.fromisoformat(r["timestamp"]).timestamp()
                    vals.append(float(v))
                    ts_list.append(t)
                except (ValueError, TypeError):
                    continue

            if len(vals) < 10:
                self._trend_card.setVisible(False)
                return

            color = {
                "cpu_percent": p["card_cpu"], "ram_percent": p["card_ram"],
                "disk_percent": p["card_disk"], "gpu_percent": p["card_gpu"],
                "process_count": p["purple"],
            }.get(metric, p["accent"])

            self._trend_curve.setPen(pg.mkPen(color, width=2))
            self._trend_curve.setData(ts_list, vals)
            self._trend_chart.setBackground(p["chart_bg"])

            # Show anomaly timestamp marker
            event_val = event_metrics.get(metric)
            if event_val is not None and ts_list:
                self._trend_anomaly_vline.setPos(ts_list[-1])
                self._trend_anomaly_vline.setVisible(True)
            else:
                self._trend_anomaly_vline.setVisible(False)

            display = metric.replace("_percent", "").replace("_count", "s").upper()
            current = vals[-1]
            avg = sum(vals) / len(vals)
            delta = current - avg
            arrow = "\u2191" if delta > 0 else "\u2193"
            self._trend_header.setText(f"Metric Trend: {display}")
            self._trend_info_label.setText(
                f"Current: {current:.1f}%  |  Window avg: {avg:.1f}%  |  "
                f"Delta: {arrow}{abs(delta):.1f}%"
            )
            self._trend_card.setVisible(True)
        except Exception:
            self._trend_card.setVisible(False)

    def _populate_forecasts(self):
        if not self.database_manager:
            self.detail_forecast.setText("N/A")
            return
        try:
            from analysis.predictive import estimate_time_to_threshold, detect_memory_leak
            p = get_palette(_current_theme)
            text_muted = p["text_muted"]
            clr_red = p["red"]
            clr_orange = p["orange"]
            clr_green = p["green"]
            disk_info = estimate_time_to_threshold(self.database_manager)
            html_lines = ["<div style='font-size:10pt; line-height:1.8;'>"]

            h = disk_info.get("hours_until_threshold")
            if h is not None:
                current_pct = disk_info.get('current', '?')
                r2 = disk_info.get('r_squared', 0)
                # Plain language first
                days = h / 24
                if days < 1:
                    time_str = f"approximately {h:.0f} hours"
                elif days < 7:
                    time_str = f"approximately {days:.1f} days"
                else:
                    time_str = f"approximately {days:.0f} days"
                urgency_color = clr_red if h < 48 else (clr_orange if h < 168 else clr_green)
                html_lines.append(
                    f"<b style='color:{urgency_color};'>\U0001f4bf Disk will reach critical 95% "
                    f"in {time_str}</b><br>"
                    f"<span style='color:{text_muted}; font-size:9pt;'>"
                    f"Currently at {current_pct}% \u2192 95% in ~{h:.1f}h "
                    f"(R\u00b2={r2:.2f})</span><br>"
                )
            else:
                html_lines.append(
                    f"<span style='color:{clr_green};'>\u2705 Disk: no upward trend detected</span><br>"
                )

            rows = self.database_manager.get_recent_metrics(limit=600)
            ram_series = [r.get("ram_percent") or 0 for r in rows]
            mem_info = detect_memory_leak(ram_series)
            if mem_info.get("leak_detected"):
                est = mem_info.get("estimated_hours_to_critical")
                slope = mem_info.get('avg_slope', 0)
                if est:
                    days_mem = est / 24
                    time_str_mem = (f"~{est:.0f} hours" if days_mem < 1
                                    else f"~{days_mem:.1f} days")
                    html_lines.append(
                        f"<br><b style='color:{clr_red};'>\u26a0 Memory leak suspected!</b> "
                        f"RAM may reach critical levels in {time_str_mem}<br>"
                        f"<span style='color:{text_muted}; font-size:9pt;'>"
                        f"Slope: {slope:.4f}%/sample</span>"
                    )
                else:
                    html_lines.append(
                        f"<br><b style='color:{clr_orange};'>\u26a0 Memory leak pattern detected</b> "
                        f"<span style='color:{text_muted}; font-size:9pt;'>"
                        f"(slope={slope:.4f}%/sample)</span>"
                    )
            else:
                html_lines.append(
                    f"<span style='color:{clr_green};'>\u2705 Memory: no leak pattern detected</span>"
                )

            html_lines.append("</div>")
            self.detail_forecast.setTextFormat(Qt.RichText)
            self.detail_forecast.setText("".join(html_lines))
        except Exception as exc:
            self.detail_forecast.setTextFormat(Qt.PlainText)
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
                    f"\u2022 {p_item['name']}: {p_item['memory_mb']:.0f} MB "
                    f"(baseline {p_item['baseline_memory_mb']:.0f} MB, "
                    f"+{p_item['deviation_sigma']:.1f}\u03c3)"
                    for p_item in procs[:5]
                ]
                self.detail_proc_anomalies.setText("\n".join(lines))
            else:
                self.detail_proc_anomalies.setText("No process anomalies.")
        except Exception as exc:
            self.detail_proc_anomalies.setText(f"Error: {exc}")

    # ------------------------------------------------------------------
    # Anomaly action handlers
    # ------------------------------------------------------------------
    def _reset_detail_panel(self):
        """Reset the Insights detail panel to default empty state."""
        self.detail_timestamp.setText("\u23f0  —")
        self.detail_severity.setText("Severity: —")
        self.detail_score.setText("Score: —")
        self.detail_description.setText("")
        for lbl, txt in [
            (self.detail_cpu, "CPU: N/A"), (self.detail_ram, "RAM: N/A"),
            (self.detail_disk, "Disk: N/A"), (self.detail_gpu, "GPU: N/A"),
            (self.detail_process_count, "Process Count: N/A"),
            (self.detail_top_process, "Top Process: N/A"),
        ]:
            lbl.setText(txt)
        self.detail_rootcause.setTextFormat(Qt.PlainText)
        self.detail_rootcause.setText("Select an anomaly to analyze root cause.")
        self.detail_forecast.setTextFormat(Qt.PlainText)
        self.detail_forecast.setText("N/A")
        self.detail_suggested.setTextFormat(Qt.PlainText)
        self.detail_suggested.setText("No actions required.")
        self.detail_proc_anomalies.setText("N/A")
        self._btn_acknowledge.setText("\u2714  Acknowledge")
        self._btn_snooze.setText("\u23f0  Snooze 1h")
        self._btn_dismiss.setText("\u2716  Dismiss")
        self._btn_acknowledge.setEnabled(False)
        self._btn_snooze.setEnabled(False)
        self._btn_dismiss.setEnabled(False)

    def _on_acknowledge(self):
        if not hasattr(self, "_selected_anomaly") or not self._selected_anomaly:
            return
        self._btn_acknowledge.setText("Acknowledged \u2714")
        self._btn_acknowledge.setEnabled(False)
        self._btn_snooze.setEnabled(False)
        self._btn_dismiss.setEnabled(False)
        a = self._selected_anomaly
        if self.database_manager:
            try:
                self.database_manager.update_anomaly_status(a.get("id"), "acknowledged")
            except Exception:
                pass

    def _on_snooze(self):
        if not hasattr(self, "_selected_anomaly") or not self._selected_anomaly:
            return
        self._btn_snooze.setText("Snoozed \u23f8")
        self._btn_acknowledge.setEnabled(False)
        self._btn_snooze.setEnabled(False)
        self._btn_dismiss.setEnabled(False)
        a = self._selected_anomaly
        if self.database_manager:
            try:
                self.database_manager.update_anomaly_status(a.get("id"), "snoozed")
            except Exception:
                pass

    def _on_dismiss(self):
        if not hasattr(self, "_selected_anomaly") or not self._selected_anomaly:
            return
        # Confirmation dialog to prevent accidental dismissal
        reply = QMessageBox.question(
            self, "Confirm Dismiss",
            "Are you sure you want to dismiss this anomaly?\nThis will hide it from the list.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        a = self._selected_anomaly
        self._btn_dismiss.setText("Dismissed")
        self._btn_acknowledge.setEnabled(False)
        self._btn_snooze.setEnabled(False)
        self._btn_dismiss.setEnabled(False)
        # Remove from list
        for i in range(self.anomaly_list.count()):
            item = self.anomaly_list.item(i)
            if item and item.data(Qt.UserRole) is self._selected_anomaly:
                self.anomaly_list.takeItem(i)
                break
        self._selected_anomaly = None
        # Clear detail panel
        self._reset_detail_panel()
        if self.database_manager:
            try:
                self.database_manager.update_anomaly_status(a.get("id"), "dismissed")
            except Exception:
                pass

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_responsive_spacing()

    def _apply_responsive_spacing(self):
        """Adjust margins/spacing and split sizes for compact/wide window states."""
        width = max(self.width(), 1)
        compact = width <= 1280
        wide = width >= 1650

        if hasattr(self, "_dashboard_main_layout"):
            if compact:
                self._dashboard_main_layout.setContentsMargins(14, 12, 14, 10)
                self._dashboard_main_layout.setSpacing(10)
                self._dashboard_cards_layout.setSpacing(10)
                self._dashboard_top_row.setSpacing(12)
                self._dashboard_mid_layout.setSpacing(12)
                self._dashboard_summary_layout.setSpacing(4)
                self._dashboard_btn_layout.setSpacing(6)
                self._dashboard_activity_layout.setContentsMargins(12, 8, 12, 8)
                self._dashboard_info_layout.setContentsMargins(12, 8, 12, 8)
            elif wide:
                self._dashboard_main_layout.setContentsMargins(26, 20, 26, 16)
                self._dashboard_main_layout.setSpacing(18)
                self._dashboard_cards_layout.setSpacing(18)
                self._dashboard_top_row.setSpacing(24)
                self._dashboard_mid_layout.setSpacing(24)
                self._dashboard_summary_layout.setSpacing(8)
                self._dashboard_btn_layout.setSpacing(12)
                self._dashboard_activity_layout.setContentsMargins(18, 14, 18, 14)
                self._dashboard_info_layout.setContentsMargins(18, 10, 18, 10)
            else:
                self._dashboard_main_layout.setContentsMargins(20, 16, 20, 12)
                self._dashboard_main_layout.setSpacing(14)
                self._dashboard_cards_layout.setSpacing(14)
                self._dashboard_top_row.setSpacing(18)
                self._dashboard_mid_layout.setSpacing(18)
                self._dashboard_summary_layout.setSpacing(6)
                self._dashboard_btn_layout.setSpacing(10)
                self._dashboard_activity_layout.setContentsMargins(14, 10, 14, 10)
                self._dashboard_info_layout.setContentsMargins(14, 8, 14, 8)

        if hasattr(self, "_timeline_layout"):
            if compact:
                self._timeline_layout.setContentsMargins(10, 10, 10, 8)
            elif wide:
                self._timeline_layout.setContentsMargins(18, 16, 18, 12)
            else:
                self._timeline_layout.setContentsMargins(12, 12, 12, 8)

        if hasattr(self, "_insights_main_layout"):
            if compact:
                self._insights_main_layout.setContentsMargins(10, 10, 10, 8)
                self._insights_left_layout.setContentsMargins(0, 0, 4, 0)
                self._insights_left_layout.setSpacing(6)
                self._insights_detail_layout.setContentsMargins(4, 0, 0, 0)
                self._insights_detail_layout.setSpacing(10)
                target_ratio = 0.40
            elif wide:
                self._insights_main_layout.setContentsMargins(18, 16, 18, 12)
                self._insights_left_layout.setContentsMargins(0, 0, 10, 0)
                self._insights_left_layout.setSpacing(10)
                self._insights_detail_layout.setContentsMargins(10, 0, 0, 0)
                self._insights_detail_layout.setSpacing(14)
                target_ratio = 0.34
            else:
                self._insights_main_layout.setContentsMargins(12, 12, 12, 8)
                self._insights_left_layout.setContentsMargins(0, 0, 6, 0)
                self._insights_left_layout.setSpacing(8)
                self._insights_detail_layout.setContentsMargins(6, 0, 0, 0)
                self._insights_detail_layout.setSpacing(12)
                target_ratio = 0.36

            total = max(self._insights_splitter.width(), 1)
            current = self._insights_splitter.sizes()
            target_left = max(320, min(int(total * target_ratio), 540))
            should_reset = (
                self.isMaximized()
                or not current
                or current[0] < 280
                or current[0] > int(total * 0.56)
            )
            if should_reset:
                self._insights_splitter.setSizes([target_left, max(1, total - target_left)])
