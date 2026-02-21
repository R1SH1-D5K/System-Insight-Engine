"""Unit tests for the Incident Correlator."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis.incident_correlator import correlate_incidents


class TestIncidentCorrelator(unittest.TestCase):

    def test_empty_input(self):
        self.assertEqual(correlate_incidents([]), [])

    def test_single_anomaly(self):
        anomalies = [
            {"timestamp": "2026-01-01T10:00:00", "anomaly_score": 0.8, "severity": "High", "description": "test"}
        ]
        incidents = correlate_incidents(anomalies)
        self.assertEqual(len(incidents), 1)
        self.assertEqual(incidents[0]["count"], 1)
        self.assertIn("Single anomaly", incidents[0]["summary"])

    def test_clustered_anomalies(self):
        anomalies = [
            {"timestamp": "2026-01-01T10:00:00", "anomaly_score": 0.5, "severity": "Medium", "description": "a"},
            {"timestamp": "2026-01-01T10:01:00", "anomaly_score": 0.7, "severity": "High", "description": "b"},
            {"timestamp": "2026-01-01T10:01:30", "anomaly_score": 0.6, "severity": "Medium", "description": "c"},
        ]
        incidents = correlate_incidents(anomalies, gap_seconds=120)
        self.assertEqual(len(incidents), 1)
        self.assertEqual(incidents[0]["count"], 3)
        self.assertAlmostEqual(incidents[0]["peak_score"], 0.7)
        self.assertEqual(incidents[0]["peak_severity"], "High")

    def test_separated_anomalies(self):
        anomalies = [
            {"timestamp": "2026-01-01T10:00:00", "anomaly_score": 0.5, "severity": "Medium", "description": "a"},
            {"timestamp": "2026-01-01T10:10:00", "anomaly_score": 0.8, "severity": "High", "description": "b"},
        ]
        incidents = correlate_incidents(anomalies, gap_seconds=120)
        self.assertEqual(len(incidents), 2)
        # Newest first
        self.assertEqual(incidents[0]["peak_severity"], "High")

    def test_multiple_clusters(self):
        anomalies = [
            {"timestamp": "2026-01-01T08:00:00", "anomaly_score": 0.3, "severity": "Low", "description": "a"},
            {"timestamp": "2026-01-01T08:00:30", "anomaly_score": 0.4, "severity": "Low", "description": "b"},
            {"timestamp": "2026-01-01T12:00:00", "anomaly_score": 0.9, "severity": "High", "description": "c"},
            {"timestamp": "2026-01-01T12:01:00", "anomaly_score": 0.85, "severity": "High", "description": "d"},
            {"timestamp": "2026-01-01T17:00:00", "anomaly_score": 0.5, "severity": "Medium", "description": "e"},
        ]
        incidents = correlate_incidents(anomalies, gap_seconds=120)
        self.assertEqual(len(incidents), 3)

    def test_bad_timestamp_ignored(self):
        anomalies = [
            {"timestamp": "bad", "anomaly_score": 0.5, "severity": "Low", "description": "a"},
            {"timestamp": "2026-01-01T10:00:00", "anomaly_score": 0.8, "severity": "High", "description": "b"},
        ]
        incidents = correlate_incidents(anomalies)
        self.assertEqual(len(incidents), 1)


if __name__ == "__main__":
    unittest.main()
