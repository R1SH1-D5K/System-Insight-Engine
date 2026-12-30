"""
Incident Correlator — Group nearby anomalies into "incidents" and
detect cross-metric correlations.

An incident is a cluster of anomalies that occur within a short time window,
suggesting they share a common root cause (e.g., a runaway process causing
both CPU and RAM spikes over several minutes).

Cross-metric analysis identifies which metrics co-spiked during an incident,
enabling richer root-cause narratives.

Usage::

    from analysis.incident_correlator import correlate_incidents

    incidents = correlate_incidents(anomalies, gap_seconds=120)
    # Each incident: {"start": ..., "end": ..., "duration_s": ...,
    #                  "peak_score": ..., "count": ..., "anomalies": [...],
    #                  "correlated_metrics": [...], "cross_metric_summary": str}
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional


def _extract_metrics_from_anomaly(anomaly: Dict) -> Dict[str, float]:
    """Extract metric values from an anomaly dict.

    Tries ``root_cause_json`` first (parsed contributors), then falls
    back to top-level metric keys.
    """
    metrics: Dict[str, float] = {}

    # Try root_cause_json → contributors
    rc_raw = anomaly.get("root_cause_json", "")
    if rc_raw and isinstance(rc_raw, str):
        try:
            rc = json.loads(rc_raw)
            for c in rc.get("contributors", []):
                m = c.get("metric")
                v = c.get("value")
                if m and v is not None:
                    metrics[m] = float(v)
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # Fallback: direct metric keys
    for key in ("cpu_percent", "ram_percent", "disk_percent",
                "gpu_percent", "process_count"):
        if key not in metrics:
            v = anomaly.get(key)
            if v is not None:
                try:
                    metrics[key] = float(v)
                except (TypeError, ValueError):
                    pass

    return metrics


def _identify_correlated_metrics(
    anomalies: List[Dict],
) -> List[Dict]:
    """Identify which metrics deviated together across a set of anomalies.

    Returns a list of metric dicts sorted by combined severity, each
    containing ``metric``, ``max_value``, ``avg_value``, ``hit_count``.
    """
    from collections import defaultdict

    metric_vals: Dict[str, List[float]] = defaultdict(list)

    for a in anomalies:
        m_dict = _extract_metrics_from_anomaly(a)
        for metric, val in m_dict.items():
            metric_vals[metric].append(val)

    # Also parse root-cause contributors' z-scores for severity ranking
    metric_zscore_max: Dict[str, float] = defaultdict(float)
    for a in anomalies:
        rc_raw = a.get("root_cause_json", "")
        if rc_raw and isinstance(rc_raw, str):
            try:
                rc = json.loads(rc_raw)
                for c in rc.get("contributors", []):
                    m = c.get("metric", "")
                    z = max(0.0, c.get("z", 0))
                    if m and z > metric_zscore_max[m]:
                        metric_zscore_max[m] = z
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

    results: List[Dict] = []
    for metric, vals in metric_vals.items():
        if not vals:
            continue
        results.append({
            "metric": metric,
            "max_value": round(max(vals), 2),
            "avg_value": round(sum(vals) / len(vals), 2),
            "hit_count": len(vals),
            "max_z": round(metric_zscore_max.get(metric, 0), 2),
        })

    # Sort by max_z descending, then hit_count
    results.sort(key=lambda x: (x["max_z"], x["hit_count"]), reverse=True)
    return results


def _build_cross_metric_summary(correlated: List[Dict], count: int) -> str:
    """Build a one-line description of correlated metrics."""
    if not correlated:
        return ""

    significant = [c for c in correlated if c["max_z"] >= 1.5]
    if not significant:
        return ""

    names = [c["metric"].replace("_percent", "").replace("_", " ").upper()
             for c in significant[:3]]

    if len(names) == 1:
        return f"Driven primarily by {names[0]}"
    elif len(names) == 2:
        return f"{names[0]} and {names[1]} rose together"
    else:
        return f"{', '.join(names[:-1])}, and {names[-1]} rose together"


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
        except (KeyError, TypeError, ValueError):
            continue

    if not parsed:
        return []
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

        # Cross-metric correlation analysis
        correlated = _identify_correlated_metrics(raw_anomalies)
        cross_summary = _build_cross_metric_summary(
            correlated, len(raw_anomalies)
        )
        if cross_summary and len(raw_anomalies) > 1:
            summary += f" — {cross_summary}"

        incidents.append({
            "start": start_dt.isoformat(),
            "end": end_dt.isoformat(),
            "duration_s": duration,
            "peak_score": peak_score,
            "peak_severity": peak_sev,
            "count": len(raw_anomalies),
            "anomalies": raw_anomalies,
            "summary": summary,
            "correlated_metrics": correlated,
            "cross_metric_summary": cross_summary,
        })

    # Newest first
    incidents.reverse()
    return incidents
