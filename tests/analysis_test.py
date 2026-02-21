"""
Full pipeline integration test.

Trains models, detects anomalies, runs root-cause on recent anomalies,
and prints a JSON-style summary.  Intended for manual smoke-testing:

    python tests/analysis_test.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from database.db_manager import DatabaseManager
from analysis.anomaly_detector import AnomalyDetector
from analysis.root_cause import RootCauseAnalyzer
from analysis.predictive import estimate_time_to_threshold, cpu_risk_score


def main():
    db = DatabaseManager("system_metrics.db")

    rows = db.get_all_metrics()
    if not rows:
        print("No metrics available to train or analyze.")
        return

    try:
        detector = AnomalyDetector()
    except ImportError as e:
        print("scikit-learn is required:", e)
        return

    # Train
    try:
        detector.train(rows)
    except Exception as e:
        print("Training failed:", e)
        return

    # Detect + score + persist
    try:
        existing_ts = {a["timestamp"] for a in db.get_recent_anomalies(limit=10000)}
    except Exception:
        existing_ts = set()

    new_rows = [r for r in rows if r.get("timestamp") not in existing_ts]

    # Trend risk
    anomalies_hour = db.get_anomalies_in_range(
        "2000-01-01T00:00:00",
        "2099-01-01T00:00:00",
    )
    trend = cpu_risk_score(len(anomalies_hour), 60)

    results = detector.detect_and_score(new_rows, db_manager=db, trend_risk=trend)
    print(f"Detected {len(results)} anomalies out of {len(new_rows)} new rows.")

    # Root-cause on most recent anomaly
    analyzer = RootCauseAnalyzer()
    analyzer.compute_baseline(rows)

    anomalies = db.get_recent_anomalies(limit=5)
    if anomalies:
        an = anomalies[0]
        event = db.get_metrics_by_timestamp(an["timestamp"])
        if event:
            z_list = analyzer.analyze_event(event)
            interpretation = analyzer.interpret(z_list)
            print("\n--- Root-Cause for latest anomaly ---")
            print(json.dumps(interpretation, indent=2))

    # Disk forecast
    disk = estimate_time_to_threshold(db)
    print("\n--- Disk Forecast ---")
    print(json.dumps(disk, indent=2))

    db.close()


if __name__ == "__main__":
    main()
