import sqlite3
from collections import Counter

conn = sqlite3.connect('system_metrics.db')
cur = conn.cursor()

# Burst hour
start = '2026-02-14T20:00:00'
end = '2026-02-14T21:00:00'
cur.execute("SELECT timestamp, cpu_percent, ram_percent, process_count, top_process_name FROM system_metrics WHERE timestamp >= ? AND timestamp <= ? ORDER BY timestamp ASC", (start, end))
rows = cur.fetchall()
print('BURST HOUR', start, '->', end, 'rows:', len(rows))
proc_names = [r[4] for r in rows if r[4]]
print('Top processes in burst hour:')
for name, cnt in Counter(proc_names).most_common(10):
    print(' ', cnt, name)

# Recent window (last 2 hours from latest metric)
cur.execute("SELECT timestamp FROM system_metrics ORDER BY timestamp DESC LIMIT 1")
last = cur.fetchone()
if last:
    last_ts = last[0]
    # crude ISO parsing: assume format YYYY-MM-DDTHH:MM:SS...
    base = last_ts[:19]
    # compute approximate previous 2 hours string
    # fallback: select last 720 rows (~1 hour at 5s) and summarize
    cur.execute("SELECT timestamp, cpu_percent, ram_percent, process_count, top_process_name FROM system_metrics ORDER BY timestamp DESC LIMIT 720")
    recent = cur.fetchall()
    print('\nRecent sample rows (last ~1 hour):', len(recent))
    proc_names = [r[4] for r in recent if r[4]]
    for name,cnt in Counter(proc_names).most_common(10):
        print(' ', cnt, name)

conn.close()
