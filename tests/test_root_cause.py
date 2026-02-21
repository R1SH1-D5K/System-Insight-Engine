"""Unit tests for the RootCauseAnalyzer."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis.root_cause import RootCauseAnalyzer


class TestRootCauseAnalyzer(unittest.TestCase):

    def _make_rows(self, n=100):
        """Generate n synthetic metric rows with steady values."""
        return [
            {
                "cpu_percent": 30.0,
                "ram_percent": 50.0,
                "disk_percent": 65.0,
                "gpu_percent": 20.0,
                "process_count": 200,
            }
            for _ in range(n)
        ]

    def test_baseline_computation(self):
        analyzer = RootCauseAnalyzer()
        rows = self._make_rows(50)
        analyzer.compute_baseline(rows)
        self.assertIn("cpu_percent", analyzer.baseline)
        self.assertIn("disk_percent", analyzer.baseline)
        self.assertAlmostEqual(analyzer.baseline["cpu_percent"]["mean"], 30.0)
        self.assertAlmostEqual(analyzer.baseline["disk_percent"]["mean"], 65.0)

    def test_analyze_event_ranking(self):
        analyzer = RootCauseAnalyzer()
        rows = self._make_rows(100)
        analyzer.compute_baseline(rows)

        # Spike CPU, keep others normal
        event = {
            "cpu_percent": 99.0,
            "ram_percent": 50.0,
            "disk_percent": 65.0,
            "gpu_percent": 20.0,
            "process_count": 200,
        }
        z_list = analyzer.analyze_event(event)
        # cpu_percent should be the top contributor
        self.assertEqual(z_list[0][0], "cpu_percent")
        self.assertGreater(abs(z_list[0][1]), 2.0)

    def test_interpret_returns_dict(self):
        analyzer = RootCauseAnalyzer()
        rows = self._make_rows(50)
        analyzer.compute_baseline(rows)
        event = {"cpu_percent": 95.0, "ram_percent": 50.0, "disk_percent": 65.0, "gpu_percent": 20.0, "process_count": 200}
        z_list = analyzer.analyze_event(event)
        result = analyzer.interpret(z_list)
        self.assertIn("lines", result)
        self.assertIn("actions", result)
        self.assertIn("contributors", result)
        self.assertGreater(len(result["contributors"]), 0)

    def test_window_parameter(self):
        analyzer = RootCauseAnalyzer()
        rows = self._make_rows(100)
        # Last 10 rows have different values
        for i in range(10):
            rows.append({"cpu_percent": 80.0, "ram_percent": 50.0, "disk_percent": 65.0, "gpu_percent": 20.0, "process_count": 200})
        analyzer.compute_baseline(rows, window=10)
        # Baseline should be based on last 10 rows
        self.assertAlmostEqual(analyzer.baseline["cpu_percent"]["mean"], 80.0)

    def test_empty_baseline(self):
        analyzer = RootCauseAnalyzer()
        analyzer.compute_baseline([])
        self.assertEqual(analyzer.baseline["cpu_percent"]["count"], 0)

    def test_none_gpu_handled(self):
        analyzer = RootCauseAnalyzer()
        rows = [{"cpu_percent": 30, "ram_percent": 50, "disk_percent": 65, "gpu_percent": None, "process_count": 200}] * 50
        analyzer.compute_baseline(rows)
        event = {"cpu_percent": 30, "ram_percent": 50, "disk_percent": 65, "gpu_percent": None, "process_count": 200}
        z_list = analyzer.analyze_event(event)
        # gpu_percent z-score should be 0
        gpu_z = [z for m, z, *_ in z_list if m == "gpu_percent"]
        self.assertAlmostEqual(gpu_z[0], 0.0)


if __name__ == "__main__":
    unittest.main()
