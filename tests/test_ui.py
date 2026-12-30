"""Drives the real widgets without showing a window."""

import json
from datetime import datetime, timedelta

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import config
from engine import Engine
from tests.test_engine_and_data import FakeMonitor
from ui import dialogs
from ui.main_window import MainWindow
from ui.theme import Theme
from ui.timeline import _rolling_mean


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, db, monkeypatch):
    monkeypatch.setattr(MainWindow, "_build_tray", lambda self: None)
    now = datetime.now()
    for i in range(300, 0, -1):
        if 100 < i < 160:
            continue  # the app was closed for five minutes
        db.insert_metrics((now - timedelta(seconds=5 * i)).isoformat(),
                          20, 40, 50, 100, "app", 100, gpu_percent=None)
    for minutes, severity in ((3, "High"), (20, "Low")):
        db.insert_anomaly(
            (now - timedelta(minutes=minutes)).isoformat(), 0.6, severity,
            "CPU 90% (usually 20%)", root_cause_json=json.dumps(
                {"actions": ["Look"], "contributors": [
                    {"metric": "cpu_percent", "z": 5, "value": 90, "mean": 20,
                     "contribution_pct": 80}]}))
    engine = Engine(db, monitor=FakeMonitor())
    engine.collect_once()
    win = MainWindow(engine)
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.show()
    app.processEvents()
    yield win
    win._timer.stop()
    win.close()


def test_every_tab_and_theme_paints(window, app):
    for theme in (Theme.LIGHT, Theme.DARK):
        window.set_theme(theme)
        for index in range(3):
            window.tabs.setCurrentIndex(index)
            app.processEvents()
            assert not window.grab().isNull()


def test_zoom_factor_and_live_mode(window, app):
    window.tabs.setCurrentIndex(1)
    app.processEvents()
    timeline = window.timeline
    low, high = timeline._plots[0].vb.viewRange()[0]
    timeline._zoom(0.5)
    new_low, new_high = timeline._plots[2].vb.viewRange()[0]
    assert (high - low) / (new_high - new_low) == pytest.approx(2, rel=0.01)
    assert not timeline._live
    timeline.reset_view()
    assert timeline._live


def test_timeline_shows_gap_and_hover_works_on_every_chart(window, app):
    window.tabs.setCurrentIndex(1)
    app.processEvents()
    timeline = window.timeline
    assert np.isnan(timeline._series["cpu_percent"]).sum() == 1
    for plot in timeline._plots:
        rect = plot.vb.sceneBoundingRect()
        timeline._on_hover([rect.center()])
        assert "No data" in timeline._readout.text()
        right = rect.center()
        right.setX(rect.right() - 20)
        timeline._on_hover([right])
        assert "CPU 20%" in timeline._readout.text()
    timeline._overlay.setChecked(True)
    timeline._overlay.setChecked(False)


def test_dismiss_reopen_and_snooze(window, app):
    window.tabs.setCurrentIndex(2)
    app.processEvents()
    insights = window.insights
    first = insights._selected["id"]
    insights._set_status("dismissed")
    assert insights._selected["id"] != first
    window.open_anomaly(first)
    assert insights._selected["id"] == first
    insights._set_status("active")
    insights._set_status("snoozed")
    insights._status_filter.setCurrentText("Active")
    assert insights._selected["id"] != first


def test_selection_survives_new_anomaly(window, app, db):
    window.tabs.setCurrentIndex(2)
    app.processEvents()
    selected = window.insights._selected["id"]
    db.insert_anomaly(datetime.now().isoformat(), 0.5, "Medium", "new")
    window.refresh()
    assert window.insights._selected["id"] == selected
    assert window.insights._count.text() == "3 shown"


def test_settings_dialog_applies(window, db):
    dialog = dialogs.SettingsDialog(window)
    values = dialog.values()
    assert set(values) == set(config.SETTING_TYPES)
    window.apply_settings({**values, "SAMPLING_INTERVAL_SECONDS": 9, "UI_DEFAULT_THEME": "light"})
    assert config.SAMPLING_INTERVAL_SECONDS == 9
    assert db.get_setting("UI_DEFAULT_THEME") == "light"


def test_export(db, window, tmp_path):
    data = dialogs.collect_export(db, 1, True, True, False)
    files = dialogs.write_export(data, tmp_path / "out.csv")
    assert [f.name for f in files] == ["out_metrics.csv", "out_anomalies.csv"]
    (path,) = dialogs.write_export(data, tmp_path / "out.json")
    assert len(json.loads(path.read_text("utf-8"))["anomalies"]) == 2


def test_rolling_mean_skips_gaps():
    result = _rolling_mean(np.array([2.0, 4.0, np.nan, 6.0]), window=2)
    assert result[1] == 3 and np.isnan(result[2]) and result[3] == 6
