import sqlite3, json
conn=sqlite3.connect('system_metrics.db')
cur=conn.cursor()
cur.execute('SELECT COUNT(*) FROM anomalies')
total=cur.fetchone()[0]
cur.execute('SELECT severity, COUNT(*) FROM anomalies GROUP BY severity')
sev=cur.fetchall()
cur.execute('SELECT anomaly_score FROM anomalies WHERE anomaly_score IS NOT NULL')
scores=[r[0] for r in cur.fetchall() if r[0] is not None]
out={'total': total, 'severity': {s:c for s,c in sev}, 'scores': {'avg': (sum(scores)/len(scores) if scores else None), 'min': (min(scores) if scores else None), 'max': (max(scores) if scores else None)}}
with open('scripts/anomaly_counts_after.json','w',encoding='utf-8') as f:
    json.dump(out,f,indent=2)
print('WROTE scripts/anomaly_counts_after.json')
conn.close()
