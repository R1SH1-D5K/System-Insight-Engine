import sqlite3
conn=sqlite3.connect('system_metrics.db')
cur=conn.cursor()
cur.execute('SELECT COUNT(*) FROM anomalies')
print(cur.fetchone()[0])
conn.close()
