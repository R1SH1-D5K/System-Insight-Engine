import sqlite3, json
from datetime import datetime
conn=sqlite3.connect('system_metrics.db')
cur=conn.cursor()
cur.execute('SELECT COUNT(*) FROM anomalies')
total=cur.fetchone()[0]
cur.execute('SELECT severity, COUNT(*) FROM anomalies GROUP BY severity')
sev=cur.fetchall()
cur.execute('SELECT timestamp, severity, anomaly_score, description FROM anomalies ORDER BY timestamp DESC LIMIT 20')
recent=cur.fetchall()
cur.execute('SELECT anomaly_score FROM anomalies WHERE anomaly_score IS NOT NULL')
scores=[r[0] for r in cur.fetchall() if r[0] is not None]
summary={'total': total, 'severity': {s:c for s,c in sev}, 'scores': {'avg': (sum(scores)/len(scores) if scores else None), 'min': (min(scores) if scores else None), 'max': (max(scores) if scores else None)}, 'recent': recent}
with open('scripts/anomaly_summary.json','w',encoding='utf-8') as f:
    json.dump(summary, f, default=str, indent=2)
print('WRITTEN')
conn.close()
