"""Settings, export, health breakdown, shortcuts and about dialogs."""

from __future__ import annotations

import csv
import json
import platform
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

from PySide6 import __version__ as PYSIDE_VERSION
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGridLayout, QLabel, QLineEdit, QMessageBox, QSpinBox,
    QTabWidget, QVBoxLayout, QWidget,
)

import config
from ui.theme import colors
from ui.widgets import label

SHORTCUTS = (
    ("Ctrl+1 / 2 / 3", "Dashboard, Timeline, Insights"),
    ("Ctrl+R", "Generate a PDF report"),
    ("Ctrl+E", "Export data"),
    ("Ctrl+T", "Switch between dark and light"),
    ("Ctrl+,", "Settings"),
    ("F5", "Refresh"),
    ("F1", "This list"),
)


class SettingsDialog(QDialog):
    """Edits the settings in ``config``; read the result with :meth:`values`."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(620)
        self._readers = {}
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)

        page = self._page(tabs, "General")
        self._choice(page, "Theme", "UI_DEFAULT_THEME",
                     (("Dark", "dark"), ("Light", "light"), ("Same as system", "system")))
        self._int(page, "Take a sample every", "SAMPLING_INTERVAL_SECONDS", 2, 60, " s")
        self._int(page, "Keep data for", "RETENTION_DAYS", 1, 365, " days",
                  "Older samples and anomalies are deleted automatically")
        self._check(page, "Monitor the GPU (NVIDIA only)", "ENABLE_GPU_MONITORING")

        page = self._page(tabs, "Detection")
        self._float(page, "Report from score", "ANOMALY_SCORE_THRESHOLD", 0.05, 0.95, 0.05,
                    tip="Lower finds more anomalies, including less certain ones")
        self._medium = self._float(page, "Medium from score", "SEVERITY_MEDIUM", 0.1, 1.0, 0.01)
        self._high = self._float(page, "High from score", "SEVERITY_HIGH", 0.1, 1.0, 0.01)
        self._float(page, "Expected share of outliers", "ANOMALY_CONTAMINATION",
                    0.001, 0.2, 0.005, decimals=3,
                    tip="Used the next time the model learns (every 6 hours and at start)")
        self._int(page, "Quiet time after an anomaly", "ANOMALY_COOLDOWN_SECONDS", 10, 3600, " s")
        self._check(page, "Score higher when several metrics rise together",
                    "ENABLE_MULTI_METRIC_CORRELATION")
        self._check(page, f"Learn from the last {config.ROLLING_BASELINE_DAYS} days only",
                    "ENABLE_ROLLING_BASELINE")
        self._float(page, "Drive is critical at", "DISK_THRESHOLD_PERCENT",
                    50, 99, 1, decimals=0, suffix=" %")
        self._int(page, "Track the largest", "PROCESS_TOP_N", 3, 50, " applications")
        self._float(page, "Application is unusual from", "PROCESS_SIGMA_THRESHOLD",
                    1, 10, 0.5, decimals=1, suffix=" σ")

        page = self._page(tabs, "Timeline")
        self._check(page, "Mark anomalies", "UI_SHOW_ANOMALY_MARKERS")
        self._check(page, "Show warning and critical levels", "UI_SHOW_THRESHOLD_LINES")
        self._check(page, "Show the rolling average", "UI_ROLLING_AVG_DEFAULT")

        page = self._page(tabs, "Alerts")
        self._check(page, "Show desktop notifications", "ENABLE_ANOMALY_NOTIFICATIONS")
        self._choice(page, "Alert from severity", "ALERT_MIN_SEVERITY",
                     (("Low", "Low"), ("Medium", "Medium"), ("High", "High")))
        self._int(page, "Time between alerts", "ALERT_COOLDOWN_SECONDS", 30, 3600, " s")
        self._webhook = QLineEdit(config.ALERT_WEBHOOK_URL)
        self._webhook.setPlaceholderText("https://…  (Slack, Discord; empty = off)")
        page.addRow("Webhook URL", self._webhook)
        self._readers["ALERT_WEBHOOK_URL"] = lambda: self._webhook.text().strip()

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._validate)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> Dict:
        return {key: read() for key, read in self._readers.items()}

    def _validate(self) -> None:
        problem = ""
        if self._medium.value() >= self._high.value():
            problem = "The score for High must be above the score for Medium."
        elif self._webhook.text().strip() and not self._webhook.text().strip().lower() \
                .startswith(("https://", "http://")):
            problem = "The webhook URL must start with https:// or http://."
        if problem:
            QMessageBox.warning(self, "Settings", problem)
        else:
            self.accept()

    @staticmethod
    def _page(tabs: QTabWidget, title: str) -> QFormLayout:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(12, 16, 12, 12)
        form.setVerticalSpacing(10)
        tabs.addTab(page, title)
        return form

    def _spin(self, box, form, text, key, low, high, suffix, tip):
        box.setRange(low, high)
        box.setValue(getattr(config, key))
        box.setSuffix(suffix)
        box.setToolTip(tip)
        form.addRow(text, box)
        self._readers[key] = box.value
        return box

    def _int(self, form, text, key, low, high, suffix="", tip=""):
        return self._spin(QSpinBox(), form, text, key, low, high, suffix, tip)

    def _float(self, form, text, key, low, high, step, decimals=2, suffix="", tip=""):
        box = QDoubleSpinBox()
        box.setDecimals(decimals)
        box.setSingleStep(step)
        return self._spin(box, form, text, key, low, high, suffix, tip)

    def _check(self, form, text, key) -> None:
        box = QCheckBox(text)
        box.setChecked(getattr(config, key))
        form.addRow(box)
        self._readers[key] = box.isChecked

    def _choice(self, form, text, key, options) -> None:
        box = QComboBox()
        for name, value in options:
            box.addItem(name, value)
        box.setCurrentIndex(max(0, box.findData(getattr(config, key))))
        form.addRow(text, box)
        self._readers[key] = box.currentData


class ExportDialog(QDialog):
    """Asks what to export."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export data")
        self.setMinimumWidth(340)
        form = QFormLayout(self)
        self.format = QComboBox()
        self.format.addItem("CSV (one file per kind of data)", "csv")
        self.format.addItem("JSON (one file)", "json")
        self.days = QSpinBox()
        self.days.setRange(1, 365)
        self.days.setValue(7)
        self.days.setPrefix("last ")
        self.days.setSuffix(" days")
        self.metrics = QCheckBox("Samples")
        self.metrics.setChecked(True)
        self.anomalies = QCheckBox("Anomalies")
        self.anomalies.setChecked(True)
        self.baselines = QCheckBox("Application memory baselines")
        form.addRow("Format", self.format)
        form.addRow("Period", self.days)
        for box in (self.metrics, self.anomalies, self.baselines):
            form.addRow(box)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Export…")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        for box in (self.metrics, self.anomalies, self.baselines):
            box.toggled.connect(lambda _: buttons.button(QDialogButtonBox.Ok).setEnabled(
                self.metrics.isChecked() or self.anomalies.isChecked()
                or self.baselines.isChecked()))


def collect_export(db, days: int, metrics: bool, anomalies: bool, baselines: bool) -> Dict:
    now = datetime.now()
    start, end = (now - timedelta(days=days)).isoformat(), now.isoformat()
    data: Dict[str, List[Dict]] = {}
    if metrics:
        data["metrics"] = db.get_metrics_in_range(start, end)
    if anomalies:
        data["anomalies"] = db.get_anomalies_in_range(start, end)
    if baselines:
        data["baselines"] = db.get_all_process_baselines()
    return data


def write_export(data: Dict[str, List[Dict]], path: Path) -> List[Path]:
    """Write *data* as JSON or CSV, depending on the suffix of *path*.

    CSV holds one table per file, so with several kinds of data the kind is
    added to the name.  Returns the files written.
    """
    if path.suffix.lower() == ".json":
        content = {"exported_at": datetime.now().isoformat(), **data}
        path.write_text(json.dumps(content, indent=2), encoding="utf-8")
        return [path]
    written = []
    filled = {kind: rows for kind, rows in data.items() if rows}
    for kind, rows in filled.items():
        target = path if len(filled) == 1 else path.with_name(f"{path.stem}_{kind}{path.suffix}")
        with open(target, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        written.append(target)
    return written


def run_export(db, parent) -> None:
    dialog = ExportDialog(parent)
    if dialog.exec() != QDialog.Accepted:
        return
    suffix = dialog.format.currentData()
    name = f"system_insight_{datetime.now():%Y%m%d}.{suffix}"
    chosen, _ = QFileDialog.getSaveFileName(
        parent, "Export data", str(Path.home() / name), f"{suffix.upper()} files (*.{suffix})")
    if not chosen:
        return
    data = collect_export(db, dialog.days.value(), dialog.metrics.isChecked(),
                          dialog.anomalies.isChecked(), dialog.baselines.isChecked())
    if not any(data.values()):
        QMessageBox.information(parent, "Export data", "There is no data in that period.")
        return
    try:
        files = write_export(data, Path(chosen))
    except OSError as exc:
        QMessageBox.warning(parent, "Export data", f"Could not write the file:\n{exc}")
        return
    counts = ", ".join(f"{len(rows):,} {kind}" for kind, rows in data.items())
    QMessageBox.information(parent, "Export data",
                            f"Exported {counts} to:\n" + "\n".join(map(str, files)))


def _info_dialog(parent, title: str) -> tuple:
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(20, 18, 20, 14)
    layout.setSpacing(12)
    return dialog, layout


def _finish(dialog: QDialog, layout) -> None:
    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.exec()


def build_health_dialog(parent, health: Dict) -> tuple:
    dialog, layout = _info_dialog(parent, "Health score")
    title = QLabel(f"{health['health_score']:.0f} of 100, {health['status'].lower()}")
    title.setStyleSheet("font-size: 15pt; font-weight: bold;")
    layout.addWidget(title)
    grid = QGridLayout()
    grid.setHorizontalSpacing(24)
    grid.setVerticalSpacing(6)
    for col, text in enumerate(("", "In use", "Score", "Weight")):
        grid.addWidget(label(text, "subtitle"), 0, col)
    breakdown = health["breakdown"]
    row = 1
    for key, name in (("cpu", "CPU"), ("ram", "RAM"), ("disk", "System drive"), ("gpu", "GPU")):
        entry = breakdown.get(key)
        if not entry:
            continue
        for col, text in enumerate((name, f"{entry['pct']:.0f}%",
                                    f"{entry['sub_score']:.0f}", f"{entry['weight']:.0%}")):
            grid.addWidget(label(text), row, col)
        row += 1
    layout.addLayout(grid)
    notes = []
    if breakdown["anomaly_penalty"]:
        notes.append(f"−{breakdown['anomaly_penalty']:g} for active anomalies in the last hour")
    if breakdown["process_penalty"]:
        notes.append(f"−{breakdown['process_penalty']:g} for applications using unusual memory")
    plain = (breakdown["base_score"] - breakdown["anomaly_penalty"]
             - breakdown["process_penalty"])
    if health["health_score"] < plain - 0.2:
        notes.append("Limited because one resource is at or near its critical level")
    if notes:
        layout.addWidget(label("\n".join(notes), wrap=True))
    return dialog, layout


def show_health(parent, health: Dict) -> None:
    _finish(*build_health_dialog(parent, health))


def show_shortcuts(parent) -> None:
    dialog, layout = _info_dialog(parent, "Keyboard shortcuts")
    grid = QGridLayout()
    grid.setHorizontalSpacing(24)
    for row, (keys, action) in enumerate(SHORTCUTS):
        key_label = label(keys)
        key_label.setStyleSheet(f"color: {colors()['accent_hover']}; font-weight: bold;")
        grid.addWidget(key_label, row, 0)
        grid.addWidget(label(action), row, 1)
    layout.addLayout(grid)
    _finish(dialog, layout)


def show_about(parent) -> None:
    dialog, layout = _info_dialog(parent, "About")
    title = QLabel(f"System Insight Engine {config.APP_VERSION}")
    title.setStyleSheet("font-size: 15pt; font-weight: bold;")
    layout.addWidget(title)
    layout.addWidget(label(
        "Watches this PC, learns what is normal for it and explains what is not. "
        "Data stays on this computer unless you set up a webhook.", wrap=True))
    details = label(f"Python {platform.python_version()}  ·  PySide6 {PYSIDE_VERSION}\n"
                    f"Data: {config.DATA_DIR}", "subtitle", wrap=True)
    details.setTextInteractionFlags(Qt.TextSelectableByMouse)
    layout.addWidget(details)
    _finish(dialog, layout)
