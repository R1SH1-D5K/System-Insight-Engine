import sqlite3
from datetime import datetime
import statistics

conn = sqlite3.connect("system_metrics.db")
cur = conn.cursor()
cur.execute("SELECT COUNT(*) FROM anomalies")
total = cur.fetchone()[0]

# Severity breakdown
cur.execute("SELECT severity, COUNT(*) FROM anomalies GROUP BY severity")
sev = cur.fetchall()

# Recent 30 anomalies
cur.execute("SELECT timestamp, severity, anomaly_score, description FROM anomalies ORDER BY timestamp DESC LIMIT 30")
recent = cur.fetchall()

# Scores stats
cur.execute("SELECT anomaly_score FROM anomalies WHERE anomaly_score IS NOT NULL")
scores = [r[0] for r in cur.fetchall() if r[0] is not None]
avg = statistics.mean(scores) if scores else None
mn = min(scores) if scores else None
mx = max(scores) if scores else None

# Anomalies per hour (last 24h)
cur.execute("SELECT timestamp FROM anomalies ORDER BY timestamp DESC LIMIT 1000")
rows = cur.fetchall()
counts_by_hour = {}
for r in rows:
    try:
        t = datetime.fromisoformat(r[0])
        key = t.replace(minute=0, second=0, microsecond=0)
        counts_by_hour[key] = counts_by_hour.get(key, 0) + 1
    except Exception:
        continue

# Top descriptions (simple frequency)
cur.execute("SELECT description, COUNT(*) c FROM anomalies GROUP BY description ORDER BY c DESC LIMIT 10")
top_desc = cur.fetchall()

print("ANOMALY SUMMARY")
print("Total anomalies:", total)
print("Severity breakdown:")
for s,c in sev:
    print(f"  {s}: {c}")
print()
print("Score stats:")
print("  avg:", avg, "min:", mn, "max:", mx)
print()
print("Recent anomalies (timestamp, severity, score, description):")
for t,sev,score,desc in recent:
    print(f"  {t}  {sev:7}  {score:.3f}  {desc[:80]}")
print()
print("Top descriptions:")
for d,c in top_desc:
    print(f"  {c}x  {d[:80]}")
print()
print("Anomalies per hour (recent):")
for k in sorted(counts_by_hour.keys())[-24:]:
    print(f"  {k.isoformat()}  {counts_by_hour[k]}")

conn.close()
