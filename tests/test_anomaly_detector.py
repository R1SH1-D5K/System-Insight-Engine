"""Unit tests for the AnomalyDetector (composite scoring)."""

import os
import sys
import unittest
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis.anomaly_detector import AnomalyDetector
from database.db_manager import DatabaseManager

_TEST_DB = "_test_anomaly_detector.db"


def _synthetic_rows(n=200):
    """Normal-range rows for training."""
    return [
        {
            "timestamp": f"2026-01-01T00:00:{i:02d}" if i < 60 else f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}",
            "cpu_percent": 30.0 + (i % 5),
            "ram_percent": 50.0,
            "disk_percent": 65.0,
            "gpu_percent": None,
            "process_count": 200,
        }
        for i in range(n)
    ]


class TestAnomalyDetector(unittest.TestCase):

    def test_train_and_detect(self):
        """Test that extreme values produce high anomaly scores."""
        detector = AnomalyDetector()
        rows = _synthetic_rows(200)
        detector.train(rows)

        # Test extreme row with composite scoring
        extreme = {
            "timestamp": "2026-01-01T01:00:00",
            "cpu_percent": 99.9,
            "ram_percent": 98.0,
            "disk_percent": 99.0,
            "gpu_percent": None,
            "process_count": 1000,
        }
        result = detector.score_row(extreme, trend_risk=0.0)
        # Extreme values should produce high anomaly score
        self.assertGreater(result["anomaly_score"], 0.3, "Extreme row should have elevated anomaly score")

    def test_score_row(self):
        detector = AnomalyDetector()
        rows = _synthetic_rows(200)
        detector.train(rows)

        normal_row = rows[0]
        result = detector.score_row(normal_row)
        self.assertIn("anomaly_score", result)
        self.assertIn("severity", result)
        self.assertIn("root_cause", result)

    def test_detect_and_persist(self):
        if os.path.exists(_TEST_DB):
            os.remove(_TEST_DB)
        db = DatabaseManager(_TEST_DB)
        try:
            detector = AnomalyDetector()
            rows = _synthetic_rows(200)
            detector.train(rows)

            extreme = {
                "timestamp": "2026-01-01T02:00:00",
                "cpu_percent": 99.9,
                "ram_percent": 99.0,
                "disk_percent": 99.0,
                "gpu_percent": None,
                "process_count": 1500,
            }
            results = detector.detect_and_score([extreme], db_manager=db)
            # Should detect and persist
            anomalies = db.get_recent_anomalies(limit=10)
            self.assertGreaterEqual(len(anomalies), len(results))
        finally:
            db.close()
            if os.path.exists(_TEST_DB):
                os.remove(_TEST_DB)

    def test_severity_mapping(self):
        detector = AnomalyDetector()
        self.assertEqual(detector._score_to_severity(0.9), "High")
        self.assertEqual(detector._score_to_severity(0.6), "Medium")
        self.assertEqual(detector._score_to_severity(0.3), "Low")

    def test_classify_severity_legacy(self):
        detector = AnomalyDetector()
        self.assertEqual(
            detector.classify_severity({"cpu_percent": 95, "gpu_percent": None}),
            "High",
        )
        self.assertEqual(
            detector.classify_severity({"cpu_percent": 50, "gpu_percent": None}),
            "Low",
        )


if __name__ == "__main__":
    unittest.main()
