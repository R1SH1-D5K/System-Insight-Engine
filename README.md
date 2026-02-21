# System Insight Engine

**Intelligent Local Observability Engine** — a desktop application that monitors system performance, detects anomalies using machine learning, explains root causes, forecasts resource exhaustion, and generates diagnostic reports. All processing is local; no cloud services required.

---

## Features

| Category | Capability |
|---|---|
| **Monitoring** | CPU, RAM, Disk, GPU (NVIDIA via `nvidia-smi`), process count |
| **Anomaly Detection** | IsolationForest with composite scoring (ISO + z-score + trend) |
| **Context-Aware Models** | Separate baselines for weekday-day, weekday-night, and weekend |
| **Root-Cause Analysis** | Ranked z-score attribution per metric with suggested actions |
| **Predictive Engine** | Disk time-to-full, memory-leak detection, CPU risk forecasting |
| **Process Intelligence** | Per-process memory baselines and anomaly flagging |
| **Health Score** | Single 0–100 gauge combining all risk signals |
| **Timeline** | Live chart with anomaly density shading and clickable markers |
| **Insights** | Drill-down view: contributors, forecasts, process anomalies, actions |
| **Diagnostic Report** | Export a multi-page PDF with graphs, anomaly tables, and forecasts |
| **Data Retention** | Configurable pruning of old data (default 30 days) |

---

## Quickstart

```bash
# 1. Clone & enter
git clone <repo-url>
cd system-insight-engine

# 2. Create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
python main.py
```

The UI will launch with three tabs: **Dashboard**, **Timeline**, and **Insights**. Metrics are collected every 5 seconds; anomalies are detected in the background every 60 seconds.

---

## GPU Support

GPU metrics require an NVIDIA GPU with `nvidia-smi` available in your `PATH`. If unavailable (or the GPU vendor is not NVIDIA), GPU fields gracefully degrade to "Not Available".

---

## Running Tests

```bash
# All unit tests
python -m pytest tests/ -v

# Individual test files
python tests/test_db_schema.py
python tests/test_root_cause.py
python tests/test_predictive.py
python tests/test_anomaly_detector.py

# Smoke tests (require collected data in system_metrics.db)
python tests/analysis_test.py
python tests/root_cause_test.py
```

---

## Project Structure

```
main.py                     # Entry point
config.py                   # Centralized settings & logging
database/
  db_manager.py             # Thread-safe SQLite manager
monitor/
  collector.py              # System metrics collector (psutil + nvidia-smi)
analysis/
  anomaly_detector.py       # IsolationForest + composite scoring
  root_cause.py             # Z-score root-cause analyzer
  predictive.py             # Disk forecast, memory-leak, CPU risk
  context_model.py          # Per-context IsolationForest models
  process_baseline.py       # Per-process memory/CPU baselines
  health_score.py           # Health scoring engine (0–100)
  models/                   # Persisted model artifacts (joblib)
ui/
  main_window.py            # PySide6 UI (Dashboard, Timeline, Insights)
reports/
  report_generator.py       # PDF diagnostic report builder
tests/
  test_db_schema.py         # DB unit tests
  test_root_cause.py        # Root-cause unit tests
  test_predictive.py        # Predictive engine unit tests
  test_anomaly_detector.py  # Anomaly detector unit tests
  analysis_test.py          # Full pipeline smoke test
  root_cause_test.py        # Root-cause smoke test
docs/
  architecture.md           # Architecture overview
  future-work.md            # Roadmap
```

---

## Configuration

Edit `config.py` to change:

- `SAMPLING_INTERVAL_SECONDS` — metric collection interval (default 5)
- `RETENTION_DAYS` — how long to keep data (default 30)
- Anomaly scoring weights, severity thresholds, health weights, etc.

---

## License

Local-only open-source project. See repository for license details.
