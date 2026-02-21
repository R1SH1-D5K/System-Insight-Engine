import sqlite3, json, traceback, os
from collections import Counter

OUT = {}
DB = os.path.join(os.getcwd(), 'system_metrics.db')
try:
    conn = sqlite3.connect(DB)
    cur = conn.cursor()

    # Burst hour window
    start = '2026-02-14T20:00:00'
    end = '2026-02-14T21:00:00'
    cur.execute("SELECT timestamp, cpu_percent, ram_percent, disk_percent, process_count, top_process_name FROM system_metrics WHERE timestamp >= ? AND timestamp <= ? ORDER BY timestamp ASC", (start, end))
    rows = cur.fetchall()
    rows_fmt = [
        {
            'timestamp': r[0], 'cpu': r[1], 'ram': r[2], 'disk': r[3], 'process_count': r[4], 'top_process': r[5]
        }
        for r in rows
    ]
    OUT['burst_window'] = {'start': start, 'end': end, 'rows': rows_fmt, 'count': len(rows_fmt)}
    proc_names = [r['top_process'] for r in rows_fmt if r['top_process']]
    OUT['burst_top_processes'] = Counter(proc_names).most_common(20)

    # Recent ~1 hour (~720 samples at 5s interval)
    cur.execute("SELECT timestamp, cpu_percent, ram_percent, disk_percent, process_count, top_process_name FROM system_metrics ORDER BY timestamp DESC LIMIT 720")
    recent = cur.fetchall()
    recent_fmt = [
        {
            'timestamp': r[0], 'cpu': r[1], 'ram': r[2], 'disk': r[3], 'process_count': r[4], 'top_process': r[5]
        }
        for r in recent
    ]
    OUT['recent_window'] = {'rows': recent_fmt, 'count': len(recent_fmt)}
    proc_names2 = [r['top_process'] for r in recent_fmt if r['top_process']]
    OUT['recent_top_processes'] = Counter(proc_names2).most_common(20)

    # Simple stats for process_count in burst
    counts = [r['process_count'] for r in rows_fmt if r['process_count'] is not None]
    if counts:
        OUT['burst_stats'] = {'min': min(counts), 'max': max(counts), 'avg': sum(counts)/len(counts)}
    else:
        OUT['burst_stats'] = {}

    out_path = os.path.join('scripts','inspect_burst_out.json')
    with open(out_path,'w',encoding='utf8') as f:
        json.dump(OUT,f,default=str,indent=2)
    print('WROTE', out_path)
    conn.close()
except Exception as e:
    err = traceback.format_exc()
    with open('scripts/inspect_burst_error.log','w',encoding='utf8') as ef:
        ef.write(err)
    print('ERROR - wrote scripts/inspect_burst_error.log')
