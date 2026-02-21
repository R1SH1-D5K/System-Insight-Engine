import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from database.db_manager import DatabaseManager
from analysis.health_score import HealthScorer

if __name__ == '__main__':
    db = DatabaseManager('system_metrics.db')
    scorer = HealthScorer()
    anoms = db.get_recent_anomalies(10000)
    total = len(anoms)
    missing = 0
    sum_health = 0.0
    counts = {'stable': 0, 'elevated': 0, 'critical': 0}
    records = 0
    for a in anoms:
        m = db.get_metrics_by_timestamp(a['timestamp'])
        if not m:
            missing += 1
            continue
        r = scorer.compute(
            cpu_pct=m['cpu_percent'],
            ram_pct=m['ram_percent'],
            disk_pct=m['disk_percent'],
            gpu_pct=m.get('gpu_percent'),
            anomaly_count_hour=0,
            process_anomaly_count=0,
        )
        h = r['health_score']
        sum_health += h
        records += 1
        if h >= 70:
            counts['stable'] += 1
        elif h >= 40:
            counts['elevated'] += 1
        else:
            counts['critical'] += 1

    print('total_anomalies', total)
    print('anomalies_with_metrics', records)
    print('missing_metrics_rows', missing)
    print('mean_health_at_anomalies', round(sum_health / records, 2) if records else None)
    print('counts', counts)

    if records:
        for k in counts:
            print(f"{k}_pct", round(100.0 * counts[k] / records, 1))
        flagged = counts['elevated'] + counts['critical']
        print('flagged_pct', round(100.0 * flagged / records, 1))

    db.close()
