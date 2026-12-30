"""
Predictive Engine — disk-fill forecasting, memory-leak detection, CPU risk.

All functions are lightweight (no heavy models) and have safe fallbacks
when insufficient data is available.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

import config


# ------------------------------------------------------------------
# Disk fill forecasting
# ------------------------------------------------------------------

# Forecasts further out than this say nothing useful.
_MAX_FORECAST_HOURS = 365 * 24
_MIN_R_SQUARED = 0.5
_MIN_RISE = 0.5          # percentage points the fit must rise over the history


def estimate_time_to_threshold(
    db_manager,
    disk_field: str = "disk_percent",
    threshold: Optional[float] = None,
    sample_count: Optional[int] = None,
) -> Dict:
    """Estimate the hours until disk usage reaches *threshold*.

    Uses hourly averages over the last two weeks when there is at least a day
    of history, otherwise the most recent raw samples.  A large drop (a cleanup)
    restarts the trend.  ``hours_until_threshold`` is ``None`` unless there is a
    clear, sustained rise.

    Returns a dict with ``hours_until_threshold``, ``r_squared``, ``current``
    and ``slope_per_hour`` (percentage points per hour).
    """
    threshold = config.DISK_THRESHOLD_PERCENT if threshold is None else threshold
    result = {"hours_until_threshold": None, "r_squared": 0.0,
              "current": None, "slope_per_hour": 0.0}

    rows = db_manager.get_hourly_disk_usage(days=config.DISK_FORECAST_DAYS)
    if len(rows) < 24:
        rows = db_manager.get_recent_metrics(
            limit=sample_count or config.PREDICT_SAMPLE_COUNT)
    points = [(datetime.fromisoformat(r["timestamp"]), float(r[disk_field]))
              for r in rows if r.get(disk_field) is not None]
    if not points:
        return result
    result["current"] = round(points[-1][1], 2)

    for i in range(len(points) - 1, 0, -1):
        if points[i][1] < points[i - 1][1] - 3.0:
            points = points[i:]
            break
    if len(points) < 10:
        return result

    x = np.array([(t - points[0][0]).total_seconds() / 3600.0 for t, _ in points])
    y = np.array([v for _, v in points])
    if x[-1] <= 0:
        return result
    slope, intercept = np.polyfit(x, y, 1)
    ss_res = float(np.sum((y - (slope * x + intercept)) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1e-9
    r_squared = max(0.0, 1.0 - ss_res / ss_tot)
    result["r_squared"] = round(r_squared, 4)
    result["slope_per_hour"] = round(float(slope), 6)

    current = float(y[-1])
    if (slope <= 0 or current >= threshold or r_squared < _MIN_R_SQUARED
            or slope * x[-1] < _MIN_RISE):
        return result
    hours = (threshold - current) / slope
    if hours <= _MAX_FORECAST_HOURS:
        result["hours_until_threshold"] = round(float(hours), 2)
    return result


# ------------------------------------------------------------------
# Memory-leak detection
# ------------------------------------------------------------------

def detect_memory_leak(
    series: List[float],
    window: int = 60,
    slope_threshold: float = 0.01,
    sustained_windows: int = 5,
) -> Dict:
    """Analyse a RAM-percent time series for a sustained positive slope.

    Args:
        series: ordered RAM% values (oldest → newest).
        window: number of samples per window.
        slope_threshold: minimum slope (%/sample) to count as rising.
        sustained_windows: how many consecutive windows must rise.

    Returns dict with keys:
        - ``leak_detected``: bool
        - ``rising_window_count``: int
        - ``avg_slope``: float
        - ``estimated_hours_to_critical``: float or None
    """
    if len(series) < window * 2:
        return {
            "leak_detected": False,
            "rising_window_count": 0,
            "avg_slope": 0.0,
            "estimated_hours_to_critical": None,
        }

    rising_count = 0
    slopes: List[float] = []
    idx = len(series) - window * sustained_windows
    if idx < 0:
        idx = 0

    sub = series[idx:]
    n_windows = len(sub) // window

    for w in range(n_windows):
        chunk = sub[w * window: (w + 1) * window]
        if len(chunk) < 2:
            continue
        x = np.arange(len(chunk), dtype=float)
        coeffs = np.polyfit(x, chunk, 1)
        s = coeffs[0]
        slopes.append(s)
        if s > slope_threshold:
            rising_count += 1
        else:
            rising_count = 0  # must be *consecutive*

    avg_slope = float(np.mean(slopes)) if slopes else 0.0
    leak = rising_count >= sustained_windows

    estimated = None
    if leak and avg_slope > 0 and series[-1] < 95.0:
        remaining_pct = 95.0 - series[-1]
        samples_left = remaining_pct / avg_slope
        estimated = round(
            samples_left * config.SAMPLING_INTERVAL_SECONDS / 3600.0, 2)

    return {
        "leak_detected": leak,
        "rising_window_count": rising_count,
        "avg_slope": round(avg_slope, 6),
        "estimated_hours_to_critical": estimated,
    }


# ------------------------------------------------------------------
# CPU stress probability  (legacy, kept for back-compat)
# ------------------------------------------------------------------

def cpu_risk_score(
    recent_anomaly_count: int,
    window_minutes: int = 60,
) -> float:
    """Return a normalized 0–1 CPU risk score based on anomaly frequency.

    Uses a simple frequency-based saturation function:
        risk = 1 - exp(-lambda)
    where lambda = anomaly_count / window_hours.

    .. deprecated::
        Prefer :func:`compute_live_trend_risk` which uses actual metric
        trajectories rather than a simple anomaly count.
    """
    if window_minutes <= 0 or recent_anomaly_count <= 0:
        return 0.0
    window_hours = window_minutes / 60.0
    lam = recent_anomaly_count / window_hours
    return round(1.0 - math.exp(-lam), 4)


# ------------------------------------------------------------------
# Live multi-signal trend risk  (preferred over cpu_risk_score)
# ------------------------------------------------------------------

def _linear_slope(vals: List[float]) -> float:
    """Return the linear-regression slope over *vals* (units: value/sample)."""
    n = len(vals)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    coeffs = np.polyfit(x, np.array(vals, dtype=float), 1)
    return float(coeffs[0])


def compute_live_trend_risk(rows: List[Dict]) -> float:
    """Compute a rich composite trend-risk score [0–1] from recent metric
    trajectories.

    Three signals are combined:

    * **CPU momentum** (50 %) — slope of CPU% over the last 24 samples
      (≈ 2 min @5 s).  A slope of +2 %/sample or more saturates this
      component at 1.0.
    * **RAM momentum** (30 %) — same window.  A slope of +0.5 %/sample
      saturates at 1.0 (RAM grows more slowly than CPU).
    * **Disk proximity** (20 %) — how close current disk usage is to the
      95 % critical threshold.  Linear ramp from 80 % → 0.0 to 95 % → 1.0.

    Returns:
        float between 0.0 (flat / healthy trajectory) and 1.0 (critical).
    """
    if not rows or len(rows) < 5:
        return 0.0

    window = rows[-min(24, len(rows)):]

    # ── CPU momentum ──────────────────────────────────────────────────
    cpu_vals = [float(r.get("cpu_percent") or 0.0) for r in window]
    cpu_slope = _linear_slope(cpu_vals)
    cpu_risk = max(0.0, min(1.0, cpu_slope / 2.0))

    # ── RAM momentum ──────────────────────────────────────────────────
    ram_vals = [float(r.get("ram_percent") or 0.0) for r in window]
    ram_slope = _linear_slope(ram_vals)
    ram_risk = max(0.0, min(1.0, ram_slope / 0.5))

    # ── Disk proximity to threshold ────────────────────────────────────
    disk_vals = [
        float(r["disk_percent"])
        for r in window
        if r.get("disk_percent") is not None
    ]
    if disk_vals:
        current_disk = disk_vals[-1]
        # Linear ramp: 80 % → 0.0, 95 %+ → 1.0
        disk_proximity = max(0.0, min(1.0, (current_disk - 80.0) / 15.0))
    else:
        disk_proximity = 0.0

    risk = 0.50 * cpu_risk + 0.30 * ram_risk + 0.20 * disk_proximity
    return round(min(1.0, max(0.0, risk)), 4)


__all__ = [
    "estimate_time_to_threshold",
    "detect_memory_leak",
    "cpu_risk_score",
    "compute_live_trend_risk",
]
