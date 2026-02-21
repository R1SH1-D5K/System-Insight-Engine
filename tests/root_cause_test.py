"""
Root-cause analysis smoke test.

    python tests/root_cause_test.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from database.db_manager import DatabaseManager
from analysis.root_cause import RootCauseAnalyzer


def main():
    db = DatabaseManager("system_metrics.db")

    try:
        rows = db.get_all_metrics()
        if not rows:
            print("No metric rows found in database. Run the monitor first.")
            return

        analyzer = RootCauseAnalyzer()
        analyzer.compute_baseline(rows)

        # Prefer to analyze a recorded anomaly if available
        anomalies = db.get_recent_anomalies(limit=10)
        if anomalies:
            an = anomalies[0]
            event_ts = an.get("timestamp")
            event = db.get_metrics_by_timestamp(event_ts)
            print(f"Analyzing anomaly at {event_ts} (severity={an.get('severity')})")
        else:
            event = rows[-1]
            event_ts = event.get("timestamp")
            print(f"No anomalies found — analyzing latest metrics at {event_ts}")

        if not event:
            print("Could not find event row to analyze.")
            return

        z_list = analyzer.analyze_event(event)

        print("\nSorted feature contributions (metric, z-score, value, mean, std):")
        for metric, z, val, mean, std in z_list:
            print(f"  - {metric}: z={z:+.3f}  val={val:.1f}  mean={mean:.1f}  std={std:.2f}")

        result = analyzer.interpret(z_list)
        print("\nInterpretation:")
        print(json.dumps(result, indent=2))

    finally:
        db.close()


if __name__ == "__main__":
    main()
