"""
Process-Level Intelligence — flags applications using far more memory than
they normally do.

Works on the per-application totals produced by ``monitor.collector``.
"""

from __future__ import annotations

import math
from typing import Dict, List

# Samples needed before a baseline is trusted (~10 min at one update per 30 s).
MIN_SAMPLES = 20
# Ignore growth smaller than this, however unusual it is statistically.
MIN_EXCESS_MB = 150.0


def update_baselines(db_manager, processes: List[Dict], top_n: int = 10) -> None:
    """Fold the *top_n* largest applications into their stored baselines."""
    db_manager.update_process_baselines(processes[:top_n])


def get_process_anomalies(
    db_manager,
    processes: List[Dict],
    sigma_threshold: float = 3.0,
    top_n: int = 10,
) -> List[Dict]:
    """Return applications whose memory use is more than *sigma_threshold*
    standard deviations above their own baseline, most unusual first."""
    anomalies: List[Dict] = []
    for proc in processes[:top_n]:
        baseline = db_manager.get_process_baseline(proc["name"])
        if (baseline is None or baseline["basis"] != "app"
                or (baseline["sample_count"] or 0) < MIN_SAMPLES):
            continue
        mean = baseline["median_memory_mb"] or 0.0
        # Floor sigma at 10 % so a very steady app isn't flagged for trivia.
        sigma = max(math.sqrt(baseline["memory_var"] or 0.0), mean * 0.10, 10.0)
        excess = proc["memory_mb"] - mean
        deviation = excess / sigma
        if deviation > sigma_threshold and excess > MIN_EXCESS_MB:
            anomalies.append({
                "name": proc["name"],
                "memory_mb": round(proc["memory_mb"], 1),
                "cpu_percent": round(proc["cpu_percent"], 1),
                "baseline_memory_mb": round(mean, 1),
                "sample_count": baseline["sample_count"],
                "deviation_sigma": round(deviation, 1),
            })
    anomalies.sort(key=lambda a: a["deviation_sigma"], reverse=True)
    return anomalies


__all__ = ["update_baselines", "get_process_anomalies"]
