"""
Incident Correlator — Group nearby anomalies into "incidents".

An incident is a cluster of anomalies that occur within a short time window,
suggesting they share a common root cause (e.g., a runaway process causing
both CPU and RAM spikes over several minutes).

Usage::

    from analysis.incident_correlator import correlate_incidents

    incidents = correlate_incidents(anomalies, gap_seconds=120)
    # Each incident: {"start": ..., "end": ..., "duration_s": ...,
    #                  "peak_score": ..., "count": ..., "anomalies": [...]}
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List


def correlate_incidents(
    anomalies: List[Dict],
    gap_seconds: int = 120,
) -> List[Dict]:
    """Cluster anomalies into incidents.

    Two anomalies belong to the same incident if they are within
    *gap_seconds* of each other.

    Args:
        anomalies: list of anomaly dicts with ``timestamp``, ``anomaly_score``,
                   ``severity``, ``description`` keys (newest first is fine).
        gap_seconds: maximum gap between consecutive anomalies in the same
                     incident.

    Returns:
        List of incident dicts, sorted by start time (newest first).
        Each incident contains::

            {
                "start":       str   — ISO timestamp of first anomaly,
                "end":         str   — ISO timestamp of last anomaly,
                "duration_s":  float — seconds between first and last,
                "peak_score":  float — highest anomaly score in the group,
                "peak_severity": str — highest severity label,
                "count":       int   — number of anomalies in the incident,
                "anomalies":   list  — the raw anomaly dicts in the group,
                "summary":     str   — one-line summary,
            }
    """
    if not anomalies:
        return []

    # Parse timestamps & sort chronologically
    parsed: List[tuple[datetime, Dict]] = []
    for a in anomalies:
        try:
            dt = datetime.fromisoformat(a["timestamp"])
            parsed.append((dt, a))
        except (KeyError, ValueError):
            continue

    parsed.sort(key=lambda x: x[0])

    # Greedy clustering
    gap = timedelta(seconds=gap_seconds)
    clusters: List[List[tuple[datetime, Dict]]] = []
    current: List[tuple[datetime, Dict]] = [parsed[0]]

    for dt, a in parsed[1:]:
        if dt - current[-1][0] <= gap:
            current.append((dt, a))
        else:
            clusters.append(current)
            current = [(dt, a)]
    clusters.append(current)

    # Build incident objects
    severity_rank = {"Low": 1, "Medium": 2, "High": 3}
    incidents: List[Dict] = []

    for group in clusters:
        if not group:
            continue

        start_dt = group[0][0]
        end_dt = group[-1][0]
        raw_anomalies = [g[1] for g in group]

        scores = [a.get("anomaly_score") or 0 for a in raw_anomalies]
        peak_score = max(scores) if scores else 0.0

        severities = [a.get("severity", "Low") for a in raw_anomalies]
        peak_sev = max(severities, key=lambda s: severity_rank.get(s, 0))

        duration = (end_dt - start_dt).total_seconds()

        # One-line summary
        if len(raw_anomalies) == 1:
            summary = f"Single anomaly ({peak_sev})"
        else:
            duration_str = (
                f"{duration:.0f}s" if duration < 120
                else f"{duration / 60:.1f}min"
            )
            summary = (
                f"Incident: {len(raw_anomalies)} anomalies over {duration_str} "
                f"(peak {peak_sev}, score {peak_score:.2f})"
            )

        incidents.append({
            "start": start_dt.isoformat(),
            "end": end_dt.isoformat(),
            "duration_s": duration,
            "peak_score": peak_score,
            "peak_severity": peak_sev,
            "count": len(raw_anomalies),
            "anomalies": raw_anomalies,
            "summary": summary,
        })

    # Newest first
    incidents.reverse()
    return incidents
