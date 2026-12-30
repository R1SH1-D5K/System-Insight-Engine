"""Timeline tab: metrics over time with anomaly markers."""

from __future__ import annotations

import math
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QPushButton, QVBoxLayout, QWidget,
)

import config
from ui.theme import colors, severity_color
from ui.widgets import label

METRICS = (("cpu_percent", "CPU", "card_cpu"), ("ram_percent", "RAM", "card_ram"),
           ("disk_percent", "System drive", "card_disk"), ("gpu_percent", "GPU", "card_gpu"))
WINDOWS = (("15 minutes", 15), ("1 hour", 60), ("6 hours", 360),
           ("24 hours", 1440), ("7 days", 10080))
_SYMBOLS = {"High": "t", "Medium": "d", "Low": "o"}


def _rolling_mean(values: np.ndarray, window: int = 12) -> np.ndarray:
    """Trailing mean that ignores gaps (NaN)."""
    valid = np.isfinite(values)
    total = np.cumsum(np.where(valid, values, 0.0))
    count = np.cumsum(valid)
    total[window:] = total[window:] - total[:-window].copy()
    count[window:] = count[window:] - count[:-window].copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    mean[~valid] = np.nan
    return mean


class TimelineTab(QWidget):
    anomaly_activated = Signal(int)

    def __init__(self, engine) -> None:
        super().__init__()
        self._engine = engine
        self._db = engine.db
        self._minutes = 60
        self._live = True            # follow new data until the user pans/zooms
        self._last_load = 0.0
        self._rows: List[Dict] = []  # what the readout shows, without gap rows
        self._row_times = np.array([])
        self._times = np.array([])
        self._series: Dict[str, np.ndarray] = {}
        self._anomalies: List[Dict] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 10)
        root.setSpacing(8)
        root.addLayout(self._build_toolbar())
        self._readout = label("", "subtitle")
        self._readout.setMinimumHeight(20)
        root.addWidget(self._readout)
        self._build_charts(root)
        self.apply_theme()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_toolbar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self._window = QComboBox()
        self._window.addItems([name for name, _ in WINDOWS])
        self._window.setCurrentIndex(1)
        self._window.currentIndexChanged.connect(self._on_window_changed)
        bar.addWidget(self._window)

        def button(text, tip, slot):
            widget = QPushButton(text)
            widget.setToolTip(tip)
            widget.setProperty("class", "action-sm")
            widget.clicked.connect(lambda: slot())
            bar.addWidget(widget)
            return widget

        button("−", "Zoom out", lambda: self._zoom(2.0))
        button("+", "Zoom in", lambda: self._zoom(0.5))
        self._live_button = button("Back to live", "Follow new data again", self.reset_view)
        button("‹ Anomaly", "Previous anomaly", lambda: self._jump(-1))
        button("Anomaly ›", "Next anomaly", lambda: self._jump(1))
        bar.addStretch()

        def check(text, tip, value, slot):
            widget = QCheckBox(text)
            widget.setToolTip(tip)
            widget.setChecked(value)
            widget.toggled.connect(slot)
            bar.addWidget(widget)
            return widget

        self._markers = check("Anomalies", "Mark anomalies on the charts",
                              config.UI_SHOW_ANOMALY_MARKERS, self._apply_visibility)
        self._thresholds = check("Thresholds", "Show the warning and critical levels",
                                 config.UI_SHOW_THRESHOLD_LINES, self._apply_visibility)
        self._rolling = check("Average", "Add a rolling average",
                              config.UI_ROLLING_AVG_DEFAULT, self._apply_visibility)
        self._overlay = check("Combine", "Draw all metrics in one chart",
                              False, self._apply_visibility)
        return bar

    def _build_charts(self, root) -> None:
        self._widget = pg.GraphicsLayoutWidget()
        self._widget.ci.layout.setSpacing(8)
        self._widget.ci.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self._widget, 1)

        self._plots, self._curves, self._averages = [], [], []
        self._scatters, self._lines, self._crosshairs = [], [], []
        for _ in METRICS:
            plot = self._new_plot()
            self._plots.append(plot)
            self._curves.append(plot.plot(connect="finite", fillLevel=0))
            self._averages.append(plot.plot(connect="finite"))
        self._combined = self._new_plot()
        self._combined_curves = [self._combined.plot(connect="finite") for _ in METRICS]

        for plot in (*self._plots, self._combined):
            for level in ("yellow", "red"):
                line = pg.InfiniteLine(angle=0)
                line.color_key = level
                plot.addItem(line, ignoreBounds=True)
                self._lines.append(line)
            scatter = pg.ScatterPlotItem(size=13)
            plot.addItem(scatter, ignoreBounds=True)
            self._scatters.append(scatter)
            cross = pg.InfiniteLine(angle=90)
            cross.setVisible(False)
            plot.addItem(cross, ignoreBounds=True)
            self._crosshairs.append(cross)
        for plot in (*self._plots[1:], self._combined):
            plot.setXLink(self._plots[0])

        for i, plot in enumerate(self._plots):
            self._widget.addItem(plot, row=i, col=0)
            if i < len(self._plots) - 1:
                plot.getAxis("bottom").setStyle(showValues=False)
        self._shown_combined = False

        scene = self._widget.scene()
        self._proxy = pg.SignalProxy(scene.sigMouseMoved, rateLimit=30, slot=self._on_hover)
        scene.sigMouseClicked.connect(self._on_click)

    def _new_plot(self) -> pg.PlotItem:
        plot = pg.PlotItem(axisItems={"bottom": pg.DateAxisItem()})
        plot.setYRange(0, 100, padding=0.04)
        plot.setMouseEnabled(x=True, y=False)
        plot.showGrid(x=True, y=True, alpha=0.15)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.setDownsampling(auto=True, mode="peak")
        plot.setClipToView(True)
        left = plot.getAxis("left")
        left.setWidth(44)
        left.setTicks([[(v, f"{v}%") for v in (0, 25, 50, 75, 100)]])
        plot.vb.sigRangeChangedManually.connect(lambda *_: self._set_live(False))
        return plot

    # ------------------------------------------------------------------
    # Appearance
    # ------------------------------------------------------------------

    def apply_theme(self) -> None:
        palette = colors()
        self._widget.setBackground(palette["chart_bg"])
        for plot in (*self._plots, self._combined):
            for side in ("left", "bottom"):
                plot.getAxis(side).setPen(palette["chart_grid"])
                plot.getAxis(side).setTextPen(palette["text_dim"])
        for i, (_, _, key) in enumerate(METRICS):
            fill = QColor(palette[key])
            fill.setAlpha(35)
            self._curves[i].setPen(pg.mkPen(palette[key], width=1.6))
            self._curves[i].setBrush(fill)
            self._averages[i].setPen(pg.mkPen(palette["text"], width=1.4, style=Qt.DashLine))
            self._combined_curves[i].setPen(pg.mkPen(palette[key], width=1.8))
        for line in self._lines:
            color = QColor(palette[line.color_key])
            color.setAlpha(130)
            line.setPen(pg.mkPen(color, width=1, style=Qt.DashLine))
        for cross in self._crosshairs:
            cross.setPen(pg.mkPen(palette["text_muted"], width=1))
        self._apply_visibility()

    def apply_settings(self) -> None:
        for box, value in ((self._markers, config.UI_SHOW_ANOMALY_MARKERS),
                           (self._thresholds, config.UI_SHOW_THRESHOLD_LINES),
                           (self._rolling, config.UI_ROLLING_AVG_DEFAULT)):
            with QSignalBlocker(box):
                box.setChecked(value)
        self._apply_visibility()

    def _apply_visibility(self, *_args) -> None:
        for scatter in self._scatters:
            scatter.setVisible(self._markers.isChecked())
        for line in self._lines:
            line.setVisible(self._thresholds.isChecked())
            line.setValue(config.UI_THRESHOLD_CRITICAL if line.color_key == "red"
                          else config.UI_THRESHOLD_WARNING)
        for curve in self._averages:
            curve.setVisible(self._rolling.isChecked())

        combined = self._overlay.isChecked()
        if combined != self._shown_combined:
            self._shown_combined = combined
            old, new = (self._plots, [self._combined]) if combined \
                else ([self._combined], self._plots)
            for plot in old:
                self._widget.removeItem(plot)
            for i, plot in enumerate(new):
                self._widget.addItem(plot, row=i, col=0)
        self._draw()

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh(force=True)

    def refresh(self, force: bool = False) -> None:
        """Reload data. Skipped while hidden, and rate-limited for long
        windows where one more sample would not be visible."""
        if not self.isVisible():
            return
        if not force and time.monotonic() - self._last_load < min(60, self._minutes / 12):
            return
        self._last_load = time.monotonic()

        now = datetime.now()
        start = now - timedelta(minutes=self._minutes)
        rows = self._db.get_metrics_in_range(start.isoformat(), now.isoformat())
        self._anomalies = [
            a for a in self._db.get_anomalies_in_range(start.isoformat(), now.isoformat())
            if a["status"] != "dismissed"]
        self._rows = rows

        times = np.array([datetime.fromisoformat(r["timestamp"]).timestamp() for r in rows])
        self._row_times = times
        # Insert a NaN wherever the app was not running, so no line is drawn
        # across time we know nothing about.
        gaps = np.flatnonzero(np.diff(times) > max(30, config.SAMPLING_INTERVAL_SECONDS * 4)) + 1
        self._times = np.insert(times, gaps, times[gaps - 1] + 1) if len(gaps) else times
        for key, _, _ in METRICS:
            values = np.array([np.nan if r[key] is None else r[key] for r in rows], dtype=float)
            self._series[key] = np.insert(values, gaps, np.nan) if len(gaps) else values

        self._draw()
        if self._live:
            self._plots[0].setXRange(start.timestamp(), now.timestamp(), padding=0)

    def _draw(self) -> None:
        if not self._series:
            return
        palette = colors()
        for i, (key, name, color) in enumerate(METRICS):
            values = self._series[key]
            finite = values[np.isfinite(values)]
            self._curves[i].setData(self._times, values)
            if self._rolling.isChecked():
                self._averages[i].setData(self._times, _rolling_mean(values))
            self._combined_curves[i].setData(self._times, values)
            stats = (f"avg {finite.mean():.0f}%  ·  max {finite.max():.0f}%"
                     if len(finite) else "no data in this period")
            self._plots[i].setTitle(
                f"<span style='color:{palette[color]}'><b>{name}</b></span>"
                f"&nbsp;&nbsp;<span style='color:{palette['text_dim']}'>{stats}</span>",
                size="9pt", justify="left")
        self._combined.setTitle("&nbsp;&nbsp;&nbsp;".join(
            f"<span style='color:{palette[c]}'><b>{n}</b></span>" for _, n, c in METRICS),
            size="10pt")

        spots = []
        for a in self._anomalies:
            color = severity_color(a["severity"])
            spots.append({
                "pos": (datetime.fromisoformat(a["timestamp"]).timestamp(), 96),
                "symbol": _SYMBOLS.get(a["severity"], "o"),
                "brush": color, "pen": palette["chart_bg"], "data": a["id"]})
        for scatter in self._scatters:
            scatter.setData(spots=spots)
        if not self._crosshairs[0].isVisible():
            self._show_summary()

    def _show_summary(self) -> None:
        if not self._rows:
            self._readout.setText("No data recorded in this period.")
            return
        count = len(self._anomalies)
        self._readout.setText(
            f"{len(self._rows):,} samples  ·  {count} anomal{'y' if count == 1 else 'ies'}"
            "  ·  hover to read values, drag to pan, scroll to zoom, click a marker for details")

    # ------------------------------------------------------------------
    # View control
    # ------------------------------------------------------------------

    def _set_live(self, live: bool) -> None:
        self._live = live
        self._live_button.setEnabled(not live)

    def _on_window_changed(self, index: int) -> None:
        self._minutes = WINDOWS[index][1]
        self.reset_view()

    def reset_view(self) -> None:
        self._set_live(True)
        self.refresh(force=True)

    def _zoom(self, factor: float) -> None:
        self._set_live(False)
        low, high = self._plots[0].vb.viewRange()[0]
        half = (high - low) / 2 * factor
        middle = (low + high) / 2
        # The other plots follow through their x-links.
        self._plots[0].setXRange(middle - half, middle + half, padding=0)

    def _jump(self, direction: int) -> None:
        """Centre the next/previous anomaly, wrapping around at the ends."""
        times = sorted(datetime.fromisoformat(a["timestamp"]).timestamp()
                       for a in self._anomalies)
        if not times:
            self._readout.setText("No anomalies in this period.")
            return
        low, high = self._plots[0].vb.viewRange()[0]
        middle, half = (low + high) / 2, (high - low) / 2
        if direction > 0:
            target = next((t for t in times if t > middle + 1), times[0])
        else:
            target = next((t for t in reversed(times) if t < middle - 1), times[-1])
        self._set_live(False)
        self._plots[0].setXRange(target - half, target + half, padding=0)

    # ------------------------------------------------------------------
    # Mouse
    # ------------------------------------------------------------------

    def _plot_at(self, position) -> Optional[pg.PlotItem]:
        plots = [self._combined] if self._shown_combined else self._plots
        return next((p for p in plots
                     if p.vb.sceneBoundingRect().contains(position)), None)

    def _on_hover(self, event) -> None:
        plot = self._plot_at(event[0])
        for cross in self._crosshairs:
            cross.setVisible(plot is not None and len(self._rows) > 0)
        if plot is None or not self._rows:
            self._show_summary()
            return
        x = plot.vb.mapSceneToView(event[0]).x()
        for cross in self._crosshairs:
            cross.setPos(x)
        index = int(np.clip(np.searchsorted(self._row_times, x), 0, len(self._rows) - 1))
        if index and x - self._row_times[index - 1] < self._row_times[index] - x:
            index -= 1
        if abs(self._row_times[index] - x) > max(30, config.SAMPLING_INTERVAL_SECONDS * 4):
            when = datetime.fromtimestamp(x)
            self._readout.setText(f"{when:%d %b %H:%M:%S}   No data: the app was not running")
            return
        row = self._rows[index]
        values = "   ".join(f"{name} {row[key]:.0f}%" for key, name, _ in METRICS
                            if row[key] is not None and not math.isnan(row[key]))
        self._readout.setText(
            f"{datetime.fromisoformat(row['timestamp']):%d %b %H:%M:%S}   {values}   "
            f"{row['process_count']} processes   Most memory: {row['top_process_name'] or 'unknown'}")

    def _on_click(self, event) -> None:
        if event.button() != Qt.LeftButton or not self._markers.isChecked():
            return
        plot = self._plot_at(event.scenePos())
        if plot is None or not self._anomalies:
            return
        x = plot.vb.mapSceneToView(event.scenePos()).x()
        reach = 10 * plot.vb.viewPixelSize()[0]  # ten pixels either side
        nearest = min(self._anomalies, key=lambda a: abs(
            datetime.fromisoformat(a["timestamp"]).timestamp() - x))
        distance = abs(datetime.fromisoformat(nearest["timestamp"]).timestamp() - x)
        if distance <= reach:
            self.anomaly_activated.emit(nearest["id"])


__all__ = ["TimelineTab"]
