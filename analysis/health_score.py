"""
Health Scoring Engine — system health gauge (0–100).

Computes health primarily from **current** resource utilization
(CPU, RAM, Disk, GPU), with anomaly frequency as a secondary penalty.

Previous approach was entirely anomaly-driven which created a feedback
loop (anomaly count → density + trend → permanently low score).
"""

from __future__ import annotations

from typing import Dict, List, Optional


class HealthScorer:
    """Compute a 0–100 health score based on current system state.

    The score is driven primarily by real-time resource utilization,
    not anomaly history.  This avoids the feedback loop where
    historical anomalies permanently tank the score.

    Weights (GPU present / absent):

    ============  ==========  ===========
    Component     w/ GPU      w/o GPU
    ============  ==========  ===========
    CPU           0.35        0.45
    RAM           0.30        0.35
    Disk          0.20        0.20
    GPU           0.15        —
    ============  ==========  ===========

    Secondary penalties (subtracted from base):

    * Anomaly penalty:  min(10, count × 2.5)
    * Process penalty:  min(5,  count × 1.5)
    """

    # ── utilization → sub-score ──────────────────────────────────────

    @staticmethod
    def _utilization_health(pct: float, warn: float, crit: float) -> float:
        """Map a utilization % to a 0–100 sub-score.

        * Below *warn*:  100  (healthy)
        * *warn* → *crit*:  linear 100 → 40
        * Above *crit*:  linear 40 → 0
        """
        if pct <= warn:
            return 100.0
        if pct <= crit:
            return 100.0 - 60.0 * (pct - warn) / max(crit - warn, 1.0)
        return max(0.0, 40.0 - 40.0 * (pct - crit) / max(100.0 - crit, 1.0))

    # ── main entry point ─────────────────────────────────────────────

    def compute(
        self,
        cpu_pct: float = 0.0,
        ram_pct: float = 0.0,
        disk_pct: float = 0.0,
        gpu_pct: Optional[float] = None,
        anomaly_count_hour: int = 0,
        process_anomaly_count: int = 0,
    ) -> Dict:
        """Compute the health score from current metrics.

        Args:
            cpu_pct:  Current CPU utilization (0–100).
            ram_pct:  Current RAM utilization (0–100).
            disk_pct: Current Disk utilization (0–100).
            gpu_pct:  Current GPU utilization (0–100) or *None*.
            anomaly_count_hour: Anomalies detected in the last hour.
            process_anomaly_count: Number of flagged process anomalies.

        Returns:
            Dict with ``health_score`` (0–100), ``status``, ``reason``.
        """
        cpu_h = self._utilization_health(cpu_pct, warn=60, crit=85)
        ram_h = self._utilization_health(ram_pct, warn=70, crit=90)
        disk_h = self._utilization_health(disk_pct, warn=75, crit=92)

        has_gpu = gpu_pct is not None
        if has_gpu:
            gpu_h = self._utilization_health(gpu_pct, warn=70, crit=90)
            base = cpu_h * 0.35 + ram_h * 0.30 + disk_h * 0.20 + gpu_h * 0.15
        else:
            base = cpu_h * 0.45 + ram_h * 0.35 + disk_h * 0.20

        # Secondary penalties (subtracted from base, capped)
        anomaly_penalty = min(10.0, anomaly_count_hour * 2.5)
        process_penalty = min(5.0, process_anomaly_count * 1.5)

        health = max(0.0, base - anomaly_penalty - process_penalty)

        # ── Critical-floor override ──────────────────────────────────
        # If ANY single metric is at or above its critical threshold,
        # force the score low enough that status cannot remain "Stable".
        # This prevents the weighted average from masking a dangerous
        # metric behind healthy ones (e.g., disk 87% with CPU/RAM idle
        # could still show "Stable" without this floor).
        crit_metrics = {
            "cpu": (cpu_pct, 85),
            "ram": (ram_pct, 90),
            "disk": (disk_pct, 92),
        }
        if has_gpu:
            crit_metrics["gpu"] = (gpu_pct, 90)

        any_critical = any(pct >= crit for pct, crit in crit_metrics.values())
        any_near_critical = any(
            pct >= crit - 5 for pct, crit in crit_metrics.values()
        )

        if any_critical and health > 55:
            # Hard cap: at least "Elevated"
            health = 55.0
        elif any_near_critical and health > 69:
            # Soft cap: prevent "Stable" when a metric is within 5% of critical
            health = 69.0

        health = round(health, 1)

        # Status label
        if health >= 70:
            status = "Stable"
        elif health >= 40:
            status = "Elevated"
        else:
            status = "Critical"

        # Human-readable reasons
        reasons: List[str] = []
        if cpu_pct > 85:
            reasons.append(f"CPU critical at {cpu_pct:.0f}%")
        elif cpu_pct > 60:
            reasons.append(f"CPU elevated at {cpu_pct:.0f}%")
        if ram_pct > 90:
            reasons.append(f"RAM critical at {ram_pct:.0f}%")
        elif ram_pct > 70:
            reasons.append(f"RAM elevated at {ram_pct:.0f}%")
        if disk_pct > 92:
            reasons.append(f"disk near full at {disk_pct:.0f}%")
        elif disk_pct > 75:
            reasons.append(f"disk usage elevated at {disk_pct:.0f}%")
        if has_gpu and gpu_pct > 90:
            reasons.append(f"GPU heavy load at {gpu_pct:.0f}%")
        if anomaly_count_hour > 3:
            reasons.append(f"{anomaly_count_hour} anomalies in last hour")
        if process_anomaly_count > 0:
            reasons.append(f"{process_anomaly_count} process anomalies")

        reason = "; ".join(reasons) if reasons else "system operating normally"

        return {
            "health_score": health,
            "status": status,
            "reason": reason,
            "breakdown": {
                "cpu": {"pct": cpu_pct, "sub_score": round(cpu_h, 1), "weight": 0.35 if has_gpu else 0.45},
                "ram": {"pct": ram_pct, "sub_score": round(ram_h, 1), "weight": 0.30 if has_gpu else 0.35},
                "disk": {"pct": disk_pct, "sub_score": round(disk_h, 1), "weight": 0.20},
                "gpu": {"pct": gpu_pct or 0, "sub_score": round(gpu_h, 1), "weight": 0.15} if has_gpu else None,
                "anomaly_penalty": round(anomaly_penalty, 1),
                "process_penalty": round(process_penalty, 1),
                "base_score": round(base, 1),
            },
        }


__all__ = ["HealthScorer"]
