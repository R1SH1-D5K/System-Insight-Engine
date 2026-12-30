"""Reusable widgets: gauge, metric cards, sparklines, bars, list delegate."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Dict, List, Tuple

from PySide6.QtCore import (
    Property, QEasingCurve, QPropertyAnimation, QRectF, QSize, Qt, Signal,
)
from PySide6.QtGui import QBrush, QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFrame, QLabel, QStyle, QStyledItemDelegate,
    QVBoxLayout, QWidget,
)

import config
from analysis.root_cause import describe_anomaly
from ui.theme import colors, severity_color


def ui_font(size: float, bold: bool = False) -> QFont:
    """The application font at another size/weight."""
    font = QFont(QApplication.font())
    font.setPointSizeF(size)
    font.setBold(bold)
    return font


def label(text: str = "", css_class: str = "", wrap: bool = False) -> QLabel:
    """A plain-text QLabel (process names must never be parsed as HTML)."""
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setWordWrap(wrap)
    if css_class:
        widget.setProperty("class", css_class)
    return widget


def card(title: str = "") -> Tuple[QFrame, QVBoxLayout]:
    """A bordered panel with an optional heading. Returns (frame, layout)."""
    frame = QFrame()
    frame.setProperty("class", "card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 8, 10, 8)
    layout.setSpacing(6)
    if title:
        layout.addWidget(label(title, "section-header"))
    return frame, layout


def level_color(percent: float) -> str:
    """Text colour for a utilisation percentage."""
    palette = colors()
    if percent >= config.UI_THRESHOLD_CRITICAL:
        return palette["red"]
    if percent >= config.UI_THRESHOLD_WARNING:
        return palette["orange"]
    return palette["text"]


def health_color(score: float) -> str:
    palette = colors()
    return palette["green"] if score >= 70 else (
        palette["yellow"] if score >= 40 else palette["red"])


def status_icon(color: str) -> QIcon:
    """App/tray icon: a pulse line on a disc in *color*."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(2, 2, 60, 60)
    path = QPainterPath()
    path.moveTo(12, 34)
    for x, y in ((22, 34), (28, 18), (37, 47), (43, 34), (52, 34)):
        path.lineTo(x, y)
    painter.setBrush(Qt.NoBrush)
    painter.setPen(QPen(QColor("#0f172a"), 5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.drawPath(path)
    painter.end()
    return QIcon(pixmap)


class Sparkline(QWidget):
    """Small line chart of the last few minutes."""

    MIN_RANGE = 10.0  # so that a 0.1 % wobble doesn't look like a spike

    def __init__(self, color_key: str, max_points: int = 60) -> None:
        super().__init__()
        self._color_key = color_key
        self._data: deque = deque(maxlen=max_points)
        self.setFixedHeight(34)

    def set_values(self, values: List[float]) -> None:
        self._data.clear()
        self._data.extend(values)
        self.update()

    def add_value(self, value: float) -> None:
        self._data.append(value)
        self.update()

    def paintEvent(self, _event) -> None:
        if len(self._data) < 2:
            return
        data = list(self._data)
        low, high = min(data), max(data)
        if high - low < self.MIN_RANGE:
            low = max(0.0, (low + high - self.MIN_RANGE) / 2)
            high = low + self.MIN_RANGE
        width, height = self.width(), self.height()
        step = width / (len(data) - 1)
        line = QPainterPath()
        for i, value in enumerate(data):
            y = height - 2 - (value - low) / (high - low) * (height - 4)
            line.moveTo(0, y) if i == 0 else line.lineTo(i * step, y)
        area = QPainterPath(line)
        area.lineTo(width, height)
        area.lineTo(0, height)
        area.closeSubpath()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(colors()[self._color_key])
        painter.setPen(QPen(color, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawPath(line)
        color.setAlpha(30)
        painter.fillPath(area, QBrush(color))


class HealthGauge(QWidget):
    """Ring showing the 0-100 health score; click for the breakdown."""

    clicked = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._display = 100.0
        self._status = "Starting"
        self._known = False
        self.setFixedSize(180, 180)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click to see how the score is calculated")
        self._anim = QPropertyAnimation(self, b"display", self)
        self._anim.setDuration(500)
        self._anim.setEasingCurve(QEasingCurve.InOutCubic)

    def _get_display(self) -> float:
        return self._display

    def _set_display(self, value: float) -> None:
        self._display = value
        self.update()

    display = Property(float, _get_display, _set_display)

    def set_score(self, score: float, status: str) -> None:
        self._known = True
        self._status = status
        self._anim.stop()
        self._anim.setStartValue(self._display)
        self._anim.setEndValue(float(score))
        self._anim.start()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit()

    def paintEvent(self, _event) -> None:
        palette = colors()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(14, 14, self.width() - 28, self.height() - 28)
        painter.setPen(QPen(QColor(palette["bg_surface_2"]), 11))
        painter.drawArc(rect, 0, 360 * 16)
        if self._known:
            pen = QPen(QColor(health_color(self._display)), 11)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.drawArc(rect, 90 * 16, -int(self._display / 100 * 360 * 16))
        painter.setPen(QColor(palette["text"]))
        painter.setFont(ui_font(30, bold=True))
        painter.drawText(rect.adjusted(0, -12, 0, -12), Qt.AlignCenter,
                         f"{self._display:.0f}" if self._known else "--")
        painter.setPen(QColor(palette["text_dim"]))
        painter.setFont(ui_font(10))
        painter.drawText(rect.adjusted(0, 26, 0, 26), Qt.AlignCenter, self._status)


class MetricCard(QFrame):
    """Title, current value, sparkline and a line of context."""

    def __init__(self, title: str, color_key: str) -> None:
        super().__init__()
        self._color_key = color_key
        self._percent = None
        self.setProperty("class", "card")
        self.setMinimumWidth(150)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 10, 8)
        layout.setSpacing(4)
        self._value = label("--", "value")
        self._subtitle = label("", "subtitle")
        self.sparkline = Sparkline(color_key)
        layout.addWidget(label(title, "title"))
        layout.addWidget(self._value)
        layout.addWidget(self.sparkline)
        layout.addWidget(self._subtitle)

    def set_percent(self, percent, subtitle: str) -> None:
        self._percent = percent
        self._value.setText("N/A" if percent is None else f"{percent:.1f}%")
        self._subtitle.setText(subtitle)
        self.apply_colors()

    def apply_colors(self) -> None:
        color = colors()["text_muted"] if self._percent is None \
            else level_color(self._percent)
        self._value.setStyleSheet(f"color: {color};")
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(colors()[self._color_key]))
        painter.drawRoundedRect(QRectF(1, 14, 4, self.height() - 28), 2, 2)


class ContributionBars(QWidget):
    """Horizontal bars: what each metric contributed to an anomaly."""

    ROW = 30
    NAMES = {"cpu_percent": ("CPU", "card_cpu"), "ram_percent": ("RAM", "card_ram"),
             "disk_percent": ("System drive", "card_disk"), "gpu_percent": ("GPU", "card_gpu"),
             "process_count": ("Processes", "text_muted")}

    def __init__(self) -> None:
        super().__init__()
        self._items: List[Dict] = []

    def set_items(self, contributors: List[Dict]) -> None:
        self._items = contributors
        self.setFixedHeight(len(contributors) * self.ROW)
        self.update()

    def paintEvent(self, _event) -> None:
        palette = colors()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        text_width = 235
        track = max(40, self.width() - 90 - text_width)
        for i, item in enumerate(self._items):
            name, color_key = self.NAMES.get(item["metric"], (item["metric"], "accent"))
            unit = "%" if item["metric"].endswith("_percent") else ""
            y = i * self.ROW
            painter.setPen(QColor(palette["text"]))
            painter.setFont(ui_font(10, bold=True))
            painter.drawText(QRectF(0, y, 86, self.ROW), Qt.AlignVCenter, name)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(palette["bg_surface_2"]))
            painter.drawRoundedRect(QRectF(90, y + 10, track, 10), 5, 5)
            painter.setBrush(QColor(palette[color_key]))
            painter.drawRoundedRect(QRectF(
                90, y + 10, max(10, track * item.get("contribution_pct", 0) / 100), 10), 5, 5)
            painter.setPen(QColor(palette["text_dim"]))
            painter.setFont(ui_font(9))
            painter.drawText(
                QRectF(100 + track, y, text_width - 10, self.ROW), Qt.AlignVCenter,
                f"{item.get('value', 0):.0f}{unit}, usually {item.get('mean', 0):.0f}{unit}"
                f"  ({item.get('z', 0):+.1f}σ)")


class SeverityLegend(QWidget):
    """Coloured dots explaining the severity colours."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(190, 20)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setFont(ui_font(9))
        x = 0
        for name in ("High", "Medium", "Low"):
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(severity_color(name)))
            painter.drawEllipse(x, 6, 8, 8)
            painter.setPen(QColor(colors()["text_dim"]))
            painter.drawText(x + 13, 15, name)
            x += 13 + painter.fontMetrics().horizontalAdvance(name) + 14


class AnomalyDelegate(QStyledItemDelegate):
    """Two-line anomaly rows; items without data are date separators."""

    def sizeHint(self, option, index) -> QSize:
        return QSize(0, 54 if index.data(Qt.UserRole) else 30)

    def paint(self, painter: QPainter, option, index) -> None:
        palette = colors()
        rect = QRectF(option.rect).adjusted(4, 1, -4, -1)
        data = index.data(Qt.UserRole)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)

        if not data:
            painter.setFont(ui_font(9, bold=True))
            painter.setPen(QColor(palette["text_muted"]))
            painter.drawText(rect.adjusted(6, 0, 0, 0), Qt.AlignVCenter,
                             index.data(Qt.DisplayRole) or "")
            painter.restore()
            return

        painter.setPen(Qt.NoPen)
        if option.state & QStyle.State_Selected:
            painter.setBrush(QColor(palette["selection_bg"]))
            painter.drawRoundedRect(rect, 6, 6)
        elif option.state & QStyle.State_MouseOver:
            painter.setBrush(QColor(palette["bg_surface_2"]))
            painter.drawRoundedRect(rect, 6, 6)

        status = data.get("status", "active")
        if status != "active":
            painter.setOpacity(0.6)
        painter.setBrush(QColor(severity_color(data["severity"])))
        painter.drawRoundedRect(QRectF(rect.x() + 4, rect.y() + 8, 4, rect.height() - 16), 2, 2)

        inner = rect.adjusted(18, 7, -10, -7)
        painter.setPen(QColor(palette["text"]))
        painter.setFont(ui_font(10, bold=True))
        when = datetime.fromisoformat(data["timestamp"]).strftime("%H:%M:%S")
        painter.drawText(inner, Qt.AlignTop | Qt.AlignLeft, f"{when}   {data['severity']}")

        painter.setFont(ui_font(9))
        painter.setPen(QColor(palette["text_dim"]))
        right = f"score {data.get('anomaly_score') or 0:.2f}"
        if status != "active":
            right = f"{status}  ·  {right}"
        painter.drawText(inner, Qt.AlignTop | Qt.AlignRight, right)
        text = painter.fontMetrics().elidedText(
            describe_anomaly(data), Qt.ElideRight, int(inner.width()))
        painter.drawText(inner, Qt.AlignBottom | Qt.AlignLeft, text)
        painter.restore()


def format_duration(seconds: float) -> str:
    """12s / 4m 10s / 3h 20m / 2d 4h."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {sec}s" if sec else f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


__all__ = [
    "AnomalyDelegate", "ContributionBars", "HealthGauge", "MetricCard",
    "SeverityLegend", "Sparkline", "card", "format_duration",
    "health_color", "label", "level_color", "status_icon", "ui_font",
]
