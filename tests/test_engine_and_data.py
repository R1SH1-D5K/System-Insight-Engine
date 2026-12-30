"""Engine, settings, alerts, baselines, forecasts, reports and stored data."""

import json
import time
from datetime import datetime, timedelta

import pytest

import config
from analysis import alerting
from analysis.alerting import AlertEngine
from analysis.incident_correlator import correlate_incidents
from analysis.predictive import estimate_time_to_threshold
from analysis.process_baseline import get_process_anomalies
from analysis.root_cause import RootCauseAnalyzer, describe_anomaly
from engine import Engine
from monitor.collector import SystemMonitor


class FakeMonitor:
    def __init__(self):
        self.fail = 0

    def collect_metrics(self):
        if self.fail:
            self.fail -= 1
            raise OSError("sensor glitch")
        return {
            "timestamp": datetime.now().isoformat(), "cpu_percent": 10.0,
            "ram_percent": 40.0, "disk_percent": 50.0, "process_count": 100,
            "top_process_name": "app", "top_process_memory_mb": 500.0,
            "gpu_percent": None, "gpu_memory_mb": None, "gpu_name": None,
            "disk_partitions": [],
            "processes": [{"name": "app", "memory_mb": 500.0, "cpu_percent": 1.0, "count": 1}],
        }


def add_disk_rows(db, values, step):
    start = datetime(2026, 1, 1)
    for i, value in enumerate(values):
        db.insert_metrics((start + i * step).isoformat(), 10, 40, value, 100, "a", 1)


def test_monitoring_survives_a_failed_sample(db, monkeypatch):
    monkeypatch.setattr(config, "SAMPLING_INTERVAL_SECONDS", 0)
    monitor = FakeMonitor()
    monitor.fail = 1
    engine = Engine(db, monitor=monitor)
    engine.start()
    deadline = time.time() + 8
    while not engine.snapshot() and time.time() < deadline:
        time.sleep(0.05)
    engine.stop()
    assert engine.snapshot()["health"]["status"] == "Stable"
    assert engine.is_collecting
    assert db.get_latest_metrics() is not None


def test_real_collector_sample():
    sample = SystemMonitor().collect_metrics()
    assert 0 <= sample["disk_percent"] <= 100
    assert sample["top_process_name"]
    names = [p["name"] for p in sample["processes"]]
    assert len(names) == len(set(names))
    assert "System Idle Process" not in names


def test_settings_round_trip(db):
    config.update_settings({"RETENTION_DAYS": 12, "ENABLE_GPU_MONITORING": False}, db)
    config.RETENTION_DAYS, config.ENABLE_GPU_MONITORING = 30, True
    db.set_setting("PROCESS_TOP_N", "not a number")
    assert config.load_settings(db) == 2
    assert config.RETENTION_DAYS == 12
    assert config.ENABLE_GPU_MONITORING is False
    with pytest.raises(KeyError):
        config.update_settings({"NOT_A_SETTING": 1})


def test_alert_gates(db, monkeypatch):
    # Shortly after boot the monotonic clock is below the cooldown.
    clock = [5.0]
    monkeypatch.setattr(alerting.time, "monotonic", lambda: clock[0])
    config.update_settings({"ALERT_MIN_SEVERITY": "Medium", "ALERT_COOLDOWN_SECONDS": 300,
                            "ALERT_WEBHOOK_URL": ""})
    shown = []
    alerts = AlertEngine(db)
    alerts.set_desktop_callback(shown.append)
    assert not alerts.dispatch({"severity": "Low"})
    assert alerts.dispatch({"severity": "Medium", "description": "first"})
    assert not alerts.dispatch({"severity": "Medium"})
    assert alerts.dispatch({"severity": "High"})  # escalation
    clock[0] = 400.0
    config.update_settings({"ENABLE_ANOMALY_NOTIFICATIONS": False})
    assert alerts.dispatch({"severity": "Medium"})
    assert len(shown) == 2
    assert len(db.get_recent_notifications()) == 3


def test_snooze_expires(db):
    now = datetime.now()
    row = db.insert_anomaly(now.isoformat(), 0.5, "Low", "x")
    db.update_anomaly_status(row, "snoozed", (now + timedelta(hours=1)).isoformat())
    assert db.get_recent_anomalies()[0]["status"] == "snoozed"
    db.update_anomaly_status(row, "snoozed", (now - timedelta(seconds=1)).isoformat())
    assert db.get_recent_anomalies()[0]["status"] == "active"


def test_history_uses_real_hours_and_totals(db):
    today = datetime.now().replace(hour=0, minute=1)
    noon = (today - timedelta(days=1)).replace(hour=13)
    for minute in range(3):
        db.insert_anomaly((noon + timedelta(minutes=minute)).isoformat(), 0.5, "Low", "x")
    history = RootCauseAnalyzer._enrich_with_history(db, [])
    assert history["peak_hour"] == 13
    assert history["anomaly_frequency_7d"] == 3


def test_process_baseline(db):
    normal = {"name": "app", "memory_mb": 500.0, "cpu_percent": 1.0}
    db.upsert_process_baseline("app", 20.0, 1.0)  # row written by version 1
    for _ in range(30):
        db.update_process_baselines([normal])
    assert db.get_process_baseline("app")["median_memory_mb"] == pytest.approx(500)
    assert get_process_anomalies(db, [normal]) == []
    assert get_process_anomalies(db, [{**normal, "memory_mb": 560.0}]) == []
    assert get_process_anomalies(db, [{**normal, "memory_mb": 2000.0}])[0]["name"] == "app"


def test_disk_forecast_uses_days_of_history(db):
    add_disk_rows(db, [50 + i / 24 for i in range(24 * 10)], timedelta(hours=1))
    result = estimate_time_to_threshold(db, threshold=95.0)
    assert result["hours_until_threshold"] == pytest.approx(35 * 24, rel=0.03)


def test_disk_forecast_restarts_after_cleanup_and_ignores_noise(db):
    add_disk_rows(db, [80 + i / 10 for i in range(48)] + [60.0, 60.1] * 24, timedelta(hours=1))
    assert estimate_time_to_threshold(db)["hours_until_threshold"] is None


def test_incidents_without_valid_timestamps():
    assert correlate_incidents([{"timestamp": "bad"}, {}]) == []


def test_version_1_descriptions_become_readable():
    old = ("  - disk_percent: z=+3.79  value=87.7  (mean=69.5, std=4.81)  [extreme contributor, "
           "60%];   - gpu_percent: z=-0.44  value=0.0  (mean=10.6, std=24.37)  [within normal range]")
    assert describe_anomaly({"description": old}) == "Disk 88% (usually 70%)"


def test_report_with_unusual_characters(db, tmp_path, monkeypatch):
    from reports import report_generator
    monkeypatch.setattr(report_generator, "_REPORTS_DIR", tmp_path)
    now = datetime.now()
    for i in range(20):
        db.insert_metrics((now - timedelta(seconds=5 * i)).isoformat(),
                          10, 40, 50, 100, "программа — 应用.exe", 100)
    db.insert_anomaly(now.isoformat(), 0.7, "High", "CPU ↑ — 应用 " * 20, root_cause_json=json.dumps(
        {"contributors": [{"metric": "cpu_percent", "z": 4, "value": 90, "mean": 10}],
         "actions": ["Close it — now"]}))
    path = report_generator.DiagnosticReport(db).generate(None)
    assert path.read_bytes().startswith(b"%PDF")
    assert [p.name for p in tmp_path.glob("_*.png")] == []
