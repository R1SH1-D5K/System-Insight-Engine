"""
Centralized configuration for System Insight Engine.

All tuneable constants and paths live here so they can be adjusted
without touching module internals.
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

APP_VERSION = "2.0.0"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
# Set SIE_DATA_DIR to keep the database, models, reports and log elsewhere
# (handy for trying things out without touching your real history).
_DATA_OVERRIDE = os.environ.get("SIE_DATA_DIR")
DATA_DIR = Path(_DATA_OVERRIDE).resolve() if _DATA_OVERRIDE else BASE_DIR
DB_PATH = DATA_DIR / "system_metrics.db"
MODELS_DIR = DATA_DIR / "models" if _DATA_OVERRIDE else BASE_DIR / "analysis" / "models"
REPORTS_DIR = DATA_DIR / "reports"
LOG_FILE = DATA_DIR / "system-insight-engine.log"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------
SAMPLING_INTERVAL_SECONDS: int = 5
RETENTION_DAYS: int = 30           # Rows older than this may be pruned

# ---------------------------------------------------------------------------
# UI alert color thresholds (metric percentage)
# ---------------------------------------------------------------------------
UI_THRESHOLD_CRITICAL: float = 90.0   # Red in dashboard cards/gauge
UI_THRESHOLD_WARNING: float = 75.0    # Orange in dashboard cards/gauge

# ---------------------------------------------------------------------------
# Anomaly detection weights  (must sum to 1.0)
# ---------------------------------------------------------------------------
ANOMALY_WEIGHT_ISO: float = 0.40   # IsolationForest normalized score
ANOMALY_WEIGHT_Z: float = 0.25     # Aggregate z-score magnitude
ANOMALY_WEIGHT_TREND: float = 0.15 # Trend / predictive risk
ANOMALY_WEIGHT_CONTEXT: float = 0.20  # Context-aware model signal

# Minimum composite score to persist an anomaly (filters noise)
ANOMALY_SCORE_THRESHOLD: float = 0.35

# IsolationForest contamination (fraction of expected anomalies in training data)
ANOMALY_CONTAMINATION: float = 0.02

# Minimum seconds between persisted anomalies (suppresses bursts)
ANOMALY_COOLDOWN_SECONDS: int = 120

# ---------------------------------------------------------------------------
# Severity thresholds (on final anomaly_score 0–1)
# Calibrated against observed composite-score ceiling (~0.65 with current
# weights).  High = genuinely severe multi-metric event; Medium = notable
# single-metric deviation; Low = marginal / borderline detection.
# ---------------------------------------------------------------------------
SEVERITY_HIGH: float = 0.62
SEVERITY_MEDIUM: float = 0.45

# ---------------------------------------------------------------------------
# Predictive engine
# ---------------------------------------------------------------------------
DISK_THRESHOLD_PERCENT: float = 95.0
MEM_LEAK_SLOPE_THRESHOLD: float = 0.01   # %/sample
MEM_LEAK_SUSTAINED_WINDOWS: int = 5
PREDICT_SAMPLE_COUNT: int = 120
DISK_FORECAST_DAYS: int = 14             # History used for the disk forecast

# ---------------------------------------------------------------------------
# Context model
# ---------------------------------------------------------------------------
CONTEXT_ISO_ESTIMATORS: int = 100
CONTEXT_CONTAMINATION: float = 0.02
CONTEXT_RANDOM_STATE: int = 42
MIN_CONTEXT_ROWS: int = 50          # Minimum rows before training a context model

# ---------------------------------------------------------------------------
# Health scoring weights
# ---------------------------------------------------------------------------
HEALTH_W_ANOMALY_SCORE: float = 0.30
HEALTH_W_TREND_RISK: float = 0.25
HEALTH_W_ANOMALY_DENSITY: float = 0.25
HEALTH_W_PROCESS_RISK: float = 0.20

# ---------------------------------------------------------------------------
# Process baseline
# ---------------------------------------------------------------------------
PROCESS_TOP_N: int = 10             # Track top N processes per sample
PROCESS_SIGMA_THRESHOLD: float = 3.0

# ---------------------------------------------------------------------------
# GPU monitoring
# ---------------------------------------------------------------------------
ENABLE_GPU_MONITORING: bool = True     # Enable GPU data collection (nvidia-smi)

# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------
ENABLE_ANOMALY_NOTIFICATIONS: bool = True  # Show toast notifications on anomalies

# ---------------------------------------------------------------------------
# Alerting / Notifications
# ---------------------------------------------------------------------------
ALERT_WEBHOOK_URL: str = ""            # Empty = disabled; set to Slack/Discord/etc URL
ALERT_MIN_SEVERITY: str = "High"       # Minimum severity to trigger external alert
ALERT_COOLDOWN_SECONDS: int = 300      # Minimum gap between external alerts

# ---------------------------------------------------------------------------
# Multi-metric correlation & rolling baseline
# ---------------------------------------------------------------------------
ENABLE_MULTI_METRIC_CORRELATION: bool = True   # Cross-metric anomaly correlation
ENABLE_ROLLING_BASELINE: bool = True           # Learn "normal" from recent days only
ROLLING_BASELINE_DAYS: int = 7

# ---------------------------------------------------------------------------
# UI defaults
# ---------------------------------------------------------------------------
UI_DEFAULT_THEME: str = "dark"                 # "dark", "light", or "system"
UI_SHOW_ANOMALY_MARKERS: bool = True           # Show anomaly markers on timeline
UI_SHOW_THRESHOLD_LINES: bool = True           # Show warning/critical lines on timeline
UI_ROLLING_AVG_DEFAULT: bool = False           # Rolling average enabled by default

# ---------------------------------------------------------------------------
# Runtime settings
#
# Everything listed here can be changed in the Settings dialog and is stored in
# the database.  Other modules must read these as ``config.NAME`` at the moment
# of use; ``from config import NAME`` would freeze the value at import time.
# ---------------------------------------------------------------------------

def _to_bool(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


SETTING_TYPES = {
    "SAMPLING_INTERVAL_SECONDS": int,
    "RETENTION_DAYS": int,
    "ANOMALY_COOLDOWN_SECONDS": int,
    "ANOMALY_SCORE_THRESHOLD": float,
    "SEVERITY_HIGH": float,
    "SEVERITY_MEDIUM": float,
    "ANOMALY_CONTAMINATION": float,
    "DISK_THRESHOLD_PERCENT": float,
    "PROCESS_TOP_N": int,
    "PROCESS_SIGMA_THRESHOLD": float,
    "ALERT_WEBHOOK_URL": str,
    "ALERT_MIN_SEVERITY": str,
    "ALERT_COOLDOWN_SECONDS": int,
    "ENABLE_GPU_MONITORING": _to_bool,
    "ENABLE_ANOMALY_NOTIFICATIONS": _to_bool,
    "ENABLE_MULTI_METRIC_CORRELATION": _to_bool,
    "ENABLE_ROLLING_BASELINE": _to_bool,
    "UI_DEFAULT_THEME": str,
    "UI_SHOW_ANOMALY_MARKERS": _to_bool,
    "UI_SHOW_THRESHOLD_LINES": _to_bool,
    "UI_ROLLING_AVG_DEFAULT": _to_bool,
}


def load_settings(db_manager) -> int:
    """Apply settings stored in the database. Returns how many were applied."""
    applied = 0
    for key, raw in db_manager.get_all_settings().items():
        convert = SETTING_TYPES.get(key)
        if convert is None:
            continue
        try:
            globals()[key] = convert(raw)
            applied += 1
        except (TypeError, ValueError):
            logging.getLogger("system_insight_engine").warning(
                "Ignoring invalid stored setting %s=%r", key, raw)
    return applied


def update_settings(values: dict, db_manager=None) -> None:
    """Apply *values* now and, if *db_manager* is given, persist them."""
    unknown = set(values) - set(SETTING_TYPES)
    if unknown:
        raise KeyError(f"Unknown settings: {sorted(unknown)}")
    for key, value in values.items():
        globals()[key] = SETTING_TYPES[key](value)
        if db_manager is not None:
            db_manager.set_setting(key, str(value))


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the application-wide logger."""
    logger = logging.getLogger("system_insight_engine")
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Rotating file handler – 5 MB max, keep 3 backups
    fh = RotatingFileHandler(str(LOG_FILE), maxBytes=5_000_000, backupCount=3,
                             encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler (INFO and above)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger
