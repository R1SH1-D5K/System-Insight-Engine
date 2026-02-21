"""
Process-Level Intelligence — per-process baselines and anomaly detection.

Tracks the top-N processes per sample and flags processes that deviate
significantly from their historical baseline.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import psutil

logger = logging.getLogger("system_insight_engine")


def collect_top_processes(top_n: int = 10) -> List[Dict]:
    """Return the top *top_n* processes by memory usage.

    Each entry is a dict with keys:
        - ``name``: process name
        - ``memory_mb``: RSS in megabytes
        - ``cpu_percent``: CPU usage (may be 0 on first call)
    """
    procs: List[Dict] = []
    for proc in psutil.process_iter(["name", "memory_info", "cpu_percent"]):
        try:
            info = proc.info
            mem = info.get("memory_info")
            if mem is None:
                continue
            procs.append({
                "name": info.get("name", "unknown"),
                "memory_mb": mem.rss / (1024 * 1024),
                "cpu_percent": info.get("cpu_percent") or 0.0,
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    procs.sort(key=lambda p: p["memory_mb"], reverse=True)
    return procs[:top_n]


def update_baselines(db_manager, top_n: int = 10) -> None:
    """Sample current top processes and upsert their baselines in the DB."""
    for p in collect_top_processes(top_n):
        try:
            db_manager.upsert_process_baseline(
                process_name=p["name"],
                memory_mb=p["memory_mb"],
                cpu_percent=p["cpu_percent"],
            )
        except Exception as exc:
            logger.debug("Failed to upsert baseline for %s: %s", p["name"], exc)


def get_process_anomalies(
    db_manager,
    sigma_threshold: float = 3.0,
    top_n: int = 10,
) -> List[Dict]:
    """Return a list of currently-running processes whose memory usage
    is more than *sigma_threshold* standard deviations above their
    baseline median.

    Each result dict contains:
        - ``name``, ``memory_mb``, ``cpu_percent``  (current)
        - ``baseline_memory_mb``, ``sample_count``   (historical)
        - ``deviation_sigma``                        (how many σ above)
    """
    current = collect_top_processes(top_n)
    anomalies: List[Dict] = []

    for p in current:
        baseline = db_manager.get_process_baseline(p["name"])
        if baseline is None or (baseline.get("sample_count") or 0) < 5:
            continue  # not enough history

        median_mem = baseline.get("median_memory_mb") or 0.0
        # Approximate std from median (use 15 % of median as rough σ, minimum 5 MB)
        approx_std = max(median_mem * 0.15, 5.0)
        deviation = (p["memory_mb"] - median_mem) / approx_std

        if deviation > sigma_threshold:
            anomalies.append({
                "name": p["name"],
                "memory_mb": round(p["memory_mb"], 2),
                "cpu_percent": round(p["cpu_percent"], 2),
                "baseline_memory_mb": round(median_mem, 2),
                "sample_count": baseline.get("sample_count", 0),
                "deviation_sigma": round(deviation, 2),
            })

    anomalies.sort(key=lambda a: a["deviation_sigma"], reverse=True)
    return anomalies


__all__ = [
    "collect_top_processes",
    "update_baselines",
    "get_process_anomalies",
]
