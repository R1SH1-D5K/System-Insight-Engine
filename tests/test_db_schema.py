"""Unit tests for database schema, tables, and helper methods."""

import os
import sys
import unittest
from datetime import datetime

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from database.db_manager import DatabaseManager

_TEST_DB = "_test_db_schema.db"


class TestDatabaseSchema(unittest.TestCase):
    """Verify that all tables and methods exist and work correctly."""

    def setUp(self):
        # Remove stale test DB
        if os.path.exists(_TEST_DB):
            os.remove(_TEST_DB)
        self.db = DatabaseManager(_TEST_DB)

    def tearDown(self):
        self.db.close()
        if os.path.exists(_TEST_DB):
            os.remove(_TEST_DB)

    # ---- system_metrics ----

    def test_insert_and_get_latest(self):
        ts = datetime.now().isoformat()
        self.db.insert_metrics(ts, 55.0, 60.0, 70.0, 200, "python", 100.0)
        latest = self.db.get_latest_metrics()
        self.assertIsNotNone(latest)
        self.assertAlmostEqual(latest["cpu_percent"], 55.0)

    def test_get_recent_metrics(self):
        for i in range(5):
            self.db.insert_metrics(
                f"2026-01-01T00:00:0{i}", 10 + i, 20, 30, 100, "a", 1.0
            )
        rows = self.db.get_recent_metrics(limit=3)
        self.assertEqual(len(rows), 3)
        # Should be ascending
        self.assertLessEqual(rows[0]["timestamp"], rows[-1]["timestamp"])

    def test_get_all_metrics(self):
        self.db.insert_metrics("2026-01-01T00:00:00", 10, 20, 30, 100, "a", 1.0)
        rows = self.db.get_all_metrics()
        self.assertGreaterEqual(len(rows), 1)

    def test_get_metrics_by_timestamp(self):
        ts = "2026-02-13T12:00:00"
        self.db.insert_metrics(ts, 50, 60, 70, 150, "test", 50.0)
        result = self.db.get_metrics_by_timestamp(ts)
        self.assertIsNotNone(result)
        self.assertEqual(result["timestamp"], ts)

    def test_gpu_columns_nullable(self):
        ts = datetime.now().isoformat()
        self.db.insert_metrics(ts, 50, 60, 70, 150, "x", 10.0, gpu_percent=80.0)
        m = self.db.get_latest_metrics()
        self.assertAlmostEqual(m["gpu_percent"], 80.0)
        self.assertIsNone(m["gpu_memory_mb"])

    # ---- anomalies ----

    def test_insert_and_get_anomaly(self):
        self.db.insert_anomaly("2026-01-01T00:00:00", 0.75, "Medium", "test anomaly")
        anomalies = self.db.get_recent_anomalies(limit=10)
        self.assertEqual(len(anomalies), 1)
        self.assertEqual(anomalies[0]["severity"], "Medium")
        self.assertAlmostEqual(anomalies[0]["anomaly_score"], 0.75)

    def test_anomalies_in_range(self):
        self.db.insert_anomaly("2026-01-01T10:00:00", 0.5, "Low", "a")
        self.db.insert_anomaly("2026-01-01T12:00:00", 0.9, "High", "b")
        self.db.insert_anomaly("2026-01-01T14:00:00", 0.6, "Medium", "c")

        result = self.db.get_anomalies_in_range(
            "2026-01-01T11:00:00", "2026-01-01T13:00:00"
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["severity"], "High")

    # ---- process_baselines ----

    def test_upsert_process_baseline(self):
        self.db.upsert_process_baseline("python.exe", 150.0, 5.0)
        bl = self.db.get_process_baseline("python.exe")
        self.assertIsNotNone(bl)
        self.assertEqual(bl["process_name"], "python.exe")
        self.assertAlmostEqual(bl["median_memory_mb"], 150.0)

        # Second upsert should update via EMA
        self.db.upsert_process_baseline("python.exe", 200.0, 10.0)
        bl2 = self.db.get_process_baseline("python.exe")
        self.assertGreater(bl2["median_memory_mb"], 150.0)
        self.assertEqual(bl2["sample_count"], 2)

    def test_get_all_process_baselines(self):
        self.db.upsert_process_baseline("a.exe", 10, 1)
        self.db.upsert_process_baseline("b.exe", 20, 2)
        baselines = self.db.get_all_process_baselines()
        self.assertEqual(len(baselines), 2)

    # ---- pruning ----

    def test_prune_old_data(self):
        self.db.insert_metrics("2020-01-01T00:00:00", 10, 20, 30, 100, "a", 1)
        self.db.insert_metrics(datetime.now().isoformat(), 10, 20, 30, 100, "a", 1)
        deleted = self.db.prune_old_data(days=1)
        self.assertEqual(deleted, 1)
        remaining = self.db.get_all_metrics()
        self.assertEqual(len(remaining), 1)


if __name__ == "__main__":
    unittest.main()
