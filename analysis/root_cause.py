"""
Root-Cause Analyzer — statistical feature attribution.

Computes per-metric z-scores relative to a historical baseline and
produces a ranked, human-readable explanation of contributors.
"""

import statistics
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
    ) -> Dict:
        """Produce a structured interpretation of the z-score list.

        Returns a dict with keys:
            - ``lines``: list of human-readable explanation strings.
            - ``actions``: list of suggested remediation actions.
            - ``contributors``: list of dicts with metric / z / level / pct.
        """
        if not z_list:
            return {
                "lines": ["No significant deviations detected."],
                "actions": [],
                "contributors": [],
            }

        total_abs_z = sum(abs(z) for _, z, *_ in z_list) or 1.0
        # lines intentionally starts empty — the "Root-cause summary:"
        # header used to appear here but was noise when stored in the DB
        # and displayed as a dangling bullet in the UI tooltip.
        lines: List[str] = []
        actions: List[str] = []
        contributors: List[Dict] = []

        for metric, z, val, mean, std in z_list[:top_n]:
            absz = abs(z)
            if absz > 3:
                level = "extreme contributor"
            elif absz > 2:
                level = "major contributor"
            elif absz > 1:
                level = "minor contributor"
            else:
                level = "within normal range"

            pct = (absz / total_abs_z) * 100.0
            lines.append(
                f"  - {metric}: z={z:+.2f}  value={val:.1f}  "
                f"(mean={mean:.1f}, std={std:.2f})  [{level}, {pct:.0f}%]"
            )
            contributors.append({
                "metric": metric,
                "z": round(z, 3),
                "value": round(val, 2),
                "mean": round(mean, 2),
                "std": round(std, 3),
                "level": level,
                "contribution_pct": round(pct, 1),
            })

            # Suggested actions based on the metric
            if absz > 1.5:
                actions.extend(self._suggest_action(metric, z))

        if not actions:
            actions.append("Monitor the system; no immediate action required.")

        return {
            "lines": lines,
            "actions": list(dict.fromkeys(actions)),  # deduplicate, keep order
            "contributors": contributors,
        }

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
        elif z < 0:
            suggestions.append(
                f"{metric} is unusually low — verify sensors/data collection."
            )
        return suggestions


__all__ = ["RootCauseAnalyzer"]

