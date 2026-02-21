"""Unit tests for the Predictive Engine."""

import os
import sys
import unittest
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis.predictive import (
    estimate_time_to_threshold,
    detect_memory_leak,
    cpu_risk_score,
)
from database.db_manager import DatabaseManager

_TEST_DB = "_test_predictive.db"


class TestDiskForecast(unittest.TestCase):

    def setUp(self):
        if os.path.exists(_TEST_DB):
            os.remove(_TEST_DB)
        self.db = DatabaseManager(_TEST_DB)

    def tearDown(self):
        self.db.close()
        if os.path.exists(_TEST_DB):
            os.remove(_TEST_DB)

    def test_linear_disk_growth(self):
        """Feed synthetic linear disk usage and assert time estimate is reasonable."""
        base = datetime(2026, 1, 1, 0, 0, 0)
        for i in range(120):
            ts = (base + timedelta(seconds=i * 5)).isoformat()
            # Disk grows from 50% to ~80% over 120 samples
            disk = 50.0 + (i * 0.25)
            self.db.insert_metrics(ts, 30, 50, disk, 200, "test", 10)

        result = estimate_time_to_threshold(self.db)
        self.assertIsNotNone(result["hours_until_threshold"])
        self.assertGreater(result["hours_until_threshold"], 0)
        self.assertGreater(result["r_squared"], 0.9)

    def test_declining_disk(self):
        """If disk is declining, hours_until_threshold should be None."""
        base = datetime(2026, 1, 1, 0, 0, 0)
        for i in range(50):
            ts = (base + timedelta(seconds=i * 5)).isoformat()
            disk = 90.0 - (i * 0.5)
            self.db.insert_metrics(ts, 30, 50, disk, 200, "test", 10)

        result = estimate_time_to_threshold(self.db)
        self.assertIsNone(result["hours_until_threshold"])

    def test_insufficient_data(self):
        result = estimate_time_to_threshold(self.db)
        self.assertIsNone(result["hours_until_threshold"])


class TestMemoryLeak(unittest.TestCase):

    def test_steady_series_no_leak(self):
        series = [50.0] * 200
        result = detect_memory_leak(series)
        self.assertFalse(result["leak_detected"])

    def test_rising_series_leak(self):
        # Build a series with sustained positive slope
        series = [40.0 + i * 0.05 for i in range(600)]
        result = detect_memory_leak(series, window=60, slope_threshold=0.01, sustained_windows=5)
        self.assertTrue(result["leak_detected"])

    def test_short_series(self):
        result = detect_memory_leak([50.0] * 10)
        self.assertFalse(result["leak_detected"])


class TestCPURisk(unittest.TestCase):

    def test_zero_anomalies(self):
        self.assertAlmostEqual(cpu_risk_score(0, 60), 0.0)

    def test_positive_anomalies(self):
        score = cpu_risk_score(10, 60)
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_high_anomaly_count(self):
        score = cpu_risk_score(100, 60)
        self.assertGreater(score, 0.9)


if __name__ == "__main__":
    unittest.main()
