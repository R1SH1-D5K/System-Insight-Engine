import sys
import os
import json
from datetime import datetime, timedelta

# Ensure project root is on sys.path when running from scripts/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db_manager import DatabaseManager
from analysis.anomaly_detector import AnomalyDetector
from analysis.predictive import cpu_risk_score


def main():
    db = DatabaseManager('system_metrics.db')
    anoms = db.get_recent_anomalies(limit=1)
    if not anoms:
        print(json.dumps({'error': 'no anomalies'}))
        return

    a = anoms[0]
    metrics = db.get_metrics_by_timestamp(a.get('timestamp'))
    rows = db.get_all_metrics()

    det = AnomalyDetector()
    det.train(rows)

    now = datetime.now()
    start = (now - timedelta(hours=1)).isoformat()
    end = now.isoformat()
    anomalies_hour = db.get_anomalies_in_range(start, end)
    trend = cpu_risk_score(len(anomalies_hour), 60)

    info = det.score_row(metrics, trend_risk=trend)

    result = {
        'detector_score': info,
        'db_anomaly': a,
        'metrics_at_event': metrics,
    }
    print(json.dumps(result, default=str, indent=2))


if __name__ == '__main__':
    main()
