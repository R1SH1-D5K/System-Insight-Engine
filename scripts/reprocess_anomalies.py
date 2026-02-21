"""Reprocess all historical metrics under current detection rules.

Clears the anomalies table, retrains the detector, re-scores every
metric row, and writes a summary to scripts/reprocess_result.json.
"""
import json, os, sys, traceback

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db_manager import DatabaseManager
from analysis.anomaly_detector import AnomalyDetector

RESULT_PATH = os.path.join("scripts", "reprocess_result.json")
result = {"status": "error", "detail": ""}

try:
    # --- optional context manager ---
    cm = None
    try:
        from analysis.context_model import ContextManager
        cm = ContextManager()
    except Exception:
        pass

    DB = DatabaseManager()
    rows = DB.get_all_metrics()

    # Clear anomalies
    DB._exec("DELETE FROM anomalies")
    DB.connection.commit()

    # Train
    ad = AnomalyDetector(context_manager=cm)
    ad.train(rows)

    # Reprocess in chunks
    total_persisted = 0
    chunk = 500
    for i in range(0, len(rows), chunk):
        batch = rows[i : i + chunk]
        res = ad.detect_and_score(batch, db_manager=DB)
        total_persisted += len(res)

    # Count what ended up in the DB
    cur = DB._exec("SELECT COUNT(*) FROM anomalies")
    db_total = cur.fetchone()[0]
    cur = DB._exec("SELECT severity, COUNT(*) FROM anomalies GROUP BY severity")
    breakdown = {s: c for s, c in cur.fetchall()}
    cur = DB._exec("SELECT anomaly_score FROM anomalies WHERE anomaly_score IS NOT NULL")
    scores = [r[0] for r in cur.fetchall() if r[0] is not None]

    result = {
        "status": "ok",
        "metrics_rows": len(rows),
        "total_anomalies": db_total,
        "severity": breakdown,
        "scores": {
            "avg": round(sum(scores) / len(scores), 5) if scores else None,
            "min": round(min(scores), 4) if scores else None,
            "max": round(max(scores), 4) if scores else None,
        },
        "config": {
            "threshold": ad.score_threshold,
            "cooldown": ad._cooldown_seconds,
        },
    }
    DB.close()
except Exception:
    result["detail"] = traceback.format_exc()

with open(RESULT_PATH, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)
print("DONE ->", RESULT_PATH)
