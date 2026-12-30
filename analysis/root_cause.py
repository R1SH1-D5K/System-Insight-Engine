"""
Root-Cause Analyzer — statistical feature attribution.

Computes per-metric z-scores relative to a historical baseline and
produces a ranked, human-readable explanation of contributors.
Enriches output with historical frequency, delta-from-previous-window,
and similar past incident references when a ``db_manager`` is provided.
"""

import json
import re
import statistics
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple


class RootCauseAnalyzer:
    """Statistical root-cause analyzer using z-scores.

    Usage::

        analyzer = RootCauseAnalyzer()
        analyzer.compute_baseline(historical_rows)
        z_list = analyzer.analyze_event(event_row)
        result = analyzer.interpret(z_list)
    """

    METRICS: List[str] = [
        "cpu_percent", "ram_percent", "disk_percent", "gpu_percent", "process_count",
    ]

    # Per-metric minimum standard deviation floors.  Prevents z-score
    # inflation when the model trains on data with a pathologically tight
    # distribution (e.g. disk_percent sitting at 67.5±0.65% → z=6 for a
    # benign 4% increase).  Values chosen to represent the smallest
    # meaningful swing for each metric in normal operation.
    _METRIC_MIN_STD: Dict[str, float] = {
        "cpu_percent":    3.0,   # CPU rarely has std < 3% on an idle system
        "ram_percent":    2.0,   # RAM fluctuates at least ±2% under normal load
        "disk_percent":   2.0,   # Disk changes slowly; 1-4% swings are benign
        "gpu_percent":    5.0,   # Idle GPU is noisy; small moves are harmless
        "process_count": 10.0,  # Process churn routinely swings ±10
    }

    NAMES: Dict[str, str] = {
        "cpu_percent": "CPU", "ram_percent": "RAM", "disk_percent": "Disk",
        "gpu_percent": "GPU", "process_count": "Processes",
    }

    def __init__(self) -> None:
        self.baseline: Dict[str, Dict[str, float]] = {}

    # ------------------------------------------------------------------
    # Baseline computation
    # ------------------------------------------------------------------

    def compute_baseline(
        self,
        data_rows: List[Dict],
        window: Optional[int] = None,
    ) -> None:
        """Compute mean and std for each metric from *data_rows*.

        Args:
            data_rows: List of metric dicts.
            window: If given, use only the last *window* rows.
        """
        if window is not None and window > 0:
            data_rows = data_rows[-window:]

        if not data_rows:
            self.baseline = {
                m: {"mean": 0.0, "std": 1.0, "count": 0} for m in self.METRICS
            }
            return

        baseline: Dict[str, Dict[str, float]] = {}
        for m in self.METRICS:
            vals: List[float] = []
            for r in data_rows:
                v = r.get(m)
                if v is None:
                    continue
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    continue

            if vals:
                mean = statistics.mean(vals)
                raw_std = statistics.pstdev(vals) or 1e-6
                # Apply per-metric floor so a tight historical range can't
                # inflate z-scores for benign deviations.
                std = max(raw_std, self._METRIC_MIN_STD.get(m, 1e-6))
                baseline[m] = {"mean": mean, "std": std, "count": len(vals)}
            else:
                baseline[m] = {"mean": 0.0, "std": 1.0, "count": 0}

        self.baseline = baseline

    # ------------------------------------------------------------------
    # Per-event analysis
    # ------------------------------------------------------------------

    def analyze_event(
        self, event_row: Dict,
    ) -> List[Tuple[str, float, float, float, float]]:
        """Compute z-scores for *event_row* against the stored baseline.

        Returns:
            Sorted (descending |z|) list of
            ``(metric, z, value, mean, std)`` tuples.
        """
        if not self.baseline:
            raise ValueError("Baseline not computed. Call compute_baseline() first.")

        scores: List[Tuple[str, float, float, float, float]] = []
        for m in self.METRICS:
            bl = self.baseline.get(m, {"mean": 0.0, "std": 1.0})
            mean = bl.get("mean", 0.0)
            std = bl.get("std", 1.0) or 1e-6
            val = event_row.get(m)
            if val is None:
                scores.append((m, 0.0, 0.0, mean, std))
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                fval = 0.0
            z = (fval - mean) / std
            scores.append((m, z, fval, mean, std))

        scores.sort(key=lambda x: abs(x[1]), reverse=True)
        return scores

    # ------------------------------------------------------------------
    # Human-readable interpretation
    # ------------------------------------------------------------------

    def interpret(
        self,
        z_list: List[Tuple[str, float, float, float, float]],
        top_n: int = 4,
        db_manager=None,
        previous_snapshot: Optional[Dict] = None,
    ) -> Dict:
        """Produce a structured interpretation of the z-score list.

        Args:
            z_list: Output of ``analyze_event()``.
            top_n: Maximum contributors to include.
            db_manager: Optional ``DatabaseManager`` for historical enrichment.
            previous_snapshot: Optional previous metric snapshot for delta
                computation.

        Returns a dict with keys:
            - ``lines``: list of human-readable explanation strings.
            - ``actions``: list of suggested remediation actions.
            - ``contributors``: list of dicts with metric / z / level / pct.
            - ``history``: dict of historical context (if db_manager given).
        """
        if not z_list:
            return {
                "summary": "No significant deviations detected.",
                "lines": ["No significant deviations detected."],
                "actions": [],
                "contributors": [],
                "history": {},
            }

        total_abs_z = sum(abs(z) for _, z, *_ in z_list) or 1.0
        lines: List[str] = []
        actions: List[str] = []
        contributors: List[Dict] = []

        for metric, z, val, mean, std in z_list[:top_n]:
            absz = abs(z)
            if absz > 3:
                level = "extreme"
            elif absz > 2:
                level = "major"
            elif absz > 1:
                level = "minor"
            else:
                level = "normal"

            pct = (absz / total_abs_z) * 100.0

            # Delta from previous snapshot
            delta_str = ""
            if previous_snapshot:
                prev_val = previous_snapshot.get(metric)
                if prev_val is not None:
                    try:
                        delta = val - float(prev_val)
                        arrow = "\u2191" if delta > 0 else "\u2193"
                        delta_str = f"  {arrow}{abs(delta):.1f} from prev"
                    except (TypeError, ValueError):
                        pass

            lines.append(self._describe(metric, val, mean) + delta_str)
            contributors.append({
                "metric": metric,
                "z": round(z, 3),
                "value": round(val, 2),
                "mean": round(mean, 2),
                "std": round(std, 3),
                "level": level,
                "contribution_pct": round(pct, 1),
            })

            if absz > 1.5:
                actions.extend(self._suggest_action(metric, z))

        if not actions:
            actions.append("Monitor the system; no immediate action required.")

        # Historical enrichment
        history: Dict = {}
        if db_manager is not None:
            try:
                history = self._enrich_with_history(db_manager, contributors)
            except Exception:
                pass

        notable = [line for line, c in zip(lines, contributors) if c["z"] > 1]
        return {
            "summary": "; ".join(notable) or "Unusual combination of metrics",
            "lines": lines,
            "actions": list(dict.fromkeys(actions)),
            "contributors": contributors,
            "history": history,
        }

    @classmethod
    def _describe(cls, metric: str, value: float, mean: float) -> str:
        """E.g. ``CPU 96% (usually 15%)``."""
        unit = "%" if metric.endswith("_percent") else ""
        return (f"{cls.NAMES.get(metric, metric)} {value:.0f}{unit} "
                f"(usually {mean:.0f}{unit})")

    # ------------------------------------------------------------------
    # Historical enrichment
    # ------------------------------------------------------------------

    @staticmethod
    def _enrich_with_history(
        db_manager, contributors: List[Dict],
    ) -> Dict:
        """Query DB for historical context about an anomaly.

        Returns a dict with:
            - ``anomaly_frequency_24h``: total anomalies in last 24 hours
            - ``anomaly_frequency_7d``: total anomalies in last 7 days
            - ``hourly_pattern``: list of (hour, count) showing recurring hours
            - ``similar_recent``: count of same-severity anomalies in 24h
            - ``dominant_metric_history``: how often the top metric was dominant
        """
        history: Dict = {}

        # 24-hour and 7-day frequency
        try:
            freq_24h = sum(db_manager.get_anomaly_frequency(hours=24).values())
            freq_7d = sum(db_manager.get_anomaly_frequency(hours=168).values())
            history["anomaly_frequency_24h"] = freq_24h
            history["anomaly_frequency_7d"] = freq_7d
        except Exception:
            pass

        # Hourly recurring pattern (last 7 days)
        try:
            pattern = db_manager.get_hourly_anomaly_pattern(days=7)
            history["hourly_pattern"] = pattern
            if pattern:
                peak_hour = max(pattern, key=lambda x: x["count"])
                history["peak_hour"] = peak_hour["hour"]
                history["peak_hour_count"] = peak_hour["count"]
        except Exception:
            pass

        # Check for similar recent anomalies
        try:
            recent = db_manager.get_recent_anomalies(limit=50)
            if recent and contributors:
                top_metric = contributors[0]["metric"]
                same_metric_count = 0
                for a in recent:
                    rc_raw = a.get("root_cause_json", "")
                    if not rc_raw:
                        continue
                    try:
                        rc = json.loads(rc_raw)
                        for c in rc.get("contributors", []):
                            if c.get("metric") == top_metric and abs(c.get("z", 0)) > 1.5:
                                same_metric_count += 1
                                break
                    except (json.JSONDecodeError, TypeError):
                        continue
                history["dominant_metric_recurrence"] = same_metric_count
                history["dominant_metric"] = top_metric
        except Exception:
            pass

        return history

    @staticmethod
    def _suggest_action(metric: str, z: float) -> List[str]:
        """Return suggested actions for a given metric deviation."""
        suggestions: List[str] = []
        if metric == "cpu_percent" and z > 0:
            suggestions.append("Close heavy applications or check for runaway processes.")
        elif metric == "ram_percent" and z > 0:
            suggestions.append("Free memory by closing unused applications.")
        elif metric == "disk_percent" and z > 0:
            suggestions.append("Free disk space; review large files or temp directories.")
        elif metric == "gpu_percent" and z > 0:
            suggestions.append("Check for GPU-intensive workloads (games, rendering).")
        elif metric == "process_count" and z > 0:
            suggestions.append("Review and terminate unnecessary background processes.")
        return suggestions


_V1_LINE = re.compile(
    r"- (\w+): z=([+-][\d.]+)\s+value=([\d.]+)\s+\(mean=([\d.]+)")


def describe_anomaly(anomaly: Dict) -> str:
    """One readable line for a stored anomaly.

    Version 1 stored lines such as ``- cpu_percent: z=+3.10  value=96.0
    (mean=15.0, std=8.00)``; those are translated.
    """
    text = (anomaly.get("description") or "").strip()
    if "z=" in text:
        text = "; ".join(
            RootCauseAnalyzer._describe(metric, float(value), float(mean))
            for metric, z, value, mean in _V1_LINE.findall(text) if abs(float(z)) > 1)
    return text or "Unusual combination of metrics"


__all__ = ["RootCauseAnalyzer", "describe_anomaly"]

