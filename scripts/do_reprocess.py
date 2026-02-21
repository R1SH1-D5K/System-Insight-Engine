import sys, os, json, traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reprocess_result.json")
ERR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reprocess_error.log")

try:
    from database.db_manager import DatabaseManager
    from analysis.anomaly_detector import AnomalyDetector

    cm = None
    try:
        from analysis.context_model import ContextManager
        cm = ContextManager()
    except Exception:
        pass

    DB = DatabaseManager()
    rows = DB.get_all_metrics()

    DB._exec("DELETE FROM anomalies")
    DB.connection.commit()

    ad = AnomalyDetector(context_manager=cm)
    ad.train(rows)

    for i in range(0, len(rows), 500):
        ad.detect_and_score(rows[i : i + 500], db_manager=DB)

    cur = DB._exec("SELECT COUNT(*) FROM anomalies")
    total = cur.fetchone()[0]
    cur = DB._exec("SELECT severity, COUNT(*) FROM anomalies GROUP BY severity")
    sev = {s: c for s, c in cur.fetchall()}

    r = {
        "total": total,
        "severity": sev,
        "threshold": ad.score_threshold,
        "cooldown": ad._cooldown_seconds,
    }
    with open(OUT, "w") as f:
        json.dump(r, f, indent=2)

    DB.close()
except Exception:
    with open(ERR, "w") as f:
        f.write(traceback.format_exc())
