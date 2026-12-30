"""The detector must stay quiet on harmless changes and catch real trouble."""

import random
from datetime import datetime, timedelta

import pytest

import config
from analysis.anomaly_detector import AnomalyDetector

START = datetime(2026, 1, 5, 12, 0)


def make_rows(count, start=START, **overrides):
    rng = random.Random(7)
    return [{
        "timestamp": (start + timedelta(seconds=5 * i)).isoformat(),
        "cpu_percent": max(0.0, rng.gauss(15, 5)),
        "ram_percent": rng.gauss(45, 2),
        "disk_percent": 70.0,
        "gpu_percent": max(0.0, rng.gauss(5, 3)),
        "process_count": round(rng.gauss(250, 5)),
        **overrides,
    } for i in range(count)]


@pytest.fixture(scope="module")
def detector():
    det = AnomalyDetector()
    det.train(make_rows(1500))
    return det


def test_quiet_when_disk_space_is_freed(detector):
    assert detector.detect_and_score(make_rows(60, disk_percent=5.0)) == []


def test_quiet_when_idle(detector):
    assert detector.detect_and_score(
        make_rows(60, cpu_percent=0.0, gpu_percent=0.0, process_count=180)) == []


def test_single_spike_is_ignored(detector):
    rows = make_rows(60)
    rows[30]["cpu_percent"] = 60.0
    assert detector.detect_and_score(rows) == []


@pytest.mark.parametrize("metric,value", [("cpu_percent", 97.0), ("ram_percent", 94.0)])
def test_exhaustion_is_high_and_explained(detector, metric, value):
    rows = make_rows(20) + make_rows(24, start=START + timedelta(seconds=100), **{metric: value})
    results = detector.detect_and_score(rows)
    assert results[0]["severity"] == "High"
    assert results[0]["root_cause"]["contributors"][0]["metric"] == metric
    assert "usually" in results[0]["description"]


def test_long_event_is_reported_once_with_duration(detector, db):
    rows = make_rows(40, cpu_percent=97.0)
    found = detector.detect_and_score(rows, db_manager=db)
    assert len(found) == len(db.get_recent_anomalies()) == 1
    assert found[0]["duration_s"] >= 180


def test_cooldown_blocks_repeats_but_not_escalation(detector, db):
    db.insert_anomaly(START.isoformat(), 0.4, "Low", "earlier")
    rows = make_rows(20, start=START + timedelta(seconds=5), cpu_percent=97.0)
    assert len(detector.detect_and_score(rows, db_manager=db)) == 1
    again = make_rows(6, start=START + timedelta(seconds=110), cpu_percent=97.0)
    assert detector.detect_and_score(again, db_manager=db) == []


def test_skipped_rows_are_not_reported_again(detector):
    rows = make_rows(20, cpu_percent=97.0) + make_rows(10, start=START + timedelta(seconds=100))
    assert detector.detect_and_score(rows, skip=25) == []


def test_full_disk_is_reported_once_a_day(db):
    row = {"timestamp": START.isoformat(), "disk_percent": 96.0}
    assert AnomalyDetector.check_disk(row, db)["severity"] == "High"
    row["timestamp"] = (START + timedelta(hours=5)).isoformat()
    assert AnomalyDetector.check_disk(row, db) is None
    row["timestamp"] = (START + timedelta(hours=25)).isoformat()
    assert AnomalyDetector.check_disk(row, db) is not None


def test_severity_settings_apply_immediately():
    config.update_settings({"SEVERITY_HIGH": 0.9})
    assert AnomalyDetector._score_to_severity(0.8) == "Medium"
