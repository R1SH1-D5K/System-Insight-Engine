# System Insight Engine

A desktop app that watches your PC, learns what is normal for it, and explains
what is not. It records CPU, RAM, disk, GPU and process data, flags unusual
behaviour with machine learning, forecasts when the system drive will fill up,
and exports PDF reports.

Everything runs and stays on your computer. The only outgoing traffic is the
optional alert webhook, which is off until you enter a URL.

## Quick start

Needs Python 3.11 or newer.

```bash
git clone https://github.com/R1SH1-D5K/System-Insight-Engine.git
cd System-Insight-Engine
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Anomaly detection starts after about 10 minutes of data (120 samples) and gets
better as it sees more of your normal use.

## What you see

- **Dashboard**: health score, current usage, the busiest applications and
  recent anomalies.
- **Timeline**: 15 minutes to 7 days of history. Hover to read values, drag to
  pan, scroll to zoom, click a marker to open that anomaly. Gaps mean the app
  was not running.
- **Insights**: for each anomaly, what stood out compared with normal, the trend
  around it and what to do. Acknowledge, snooze or dismiss it here.

Press F1 in the app for the keyboard shortcuts. GPU data needs an NVIDIA card.

## How detection works

1. Each sample is smoothed over three readings, so a single spike is ignored.
2. An IsolationForest looks for unusual combinations of CPU, RAM, GPU and process
   count. A sample is considered only if a metric is also clearly *above* its
   normal level. An idle PC is not an anomaly.
3. It is scored from 0 to 1:

   | Part | Weight |
   |---|---|
   | IsolationForest | 40 % |
   | Distance from normal (z-scores) | 25 % |
   | Model for this time (weekday, weeknight, weekend) | 20 % |
   | Recent trend | 15 % |

4. CPU at 95 % or RAM at 92 % for a minute is always reported as high.
5. Neighbouring samples become one event, reported at its peak.

Disk usage is kept out of the model because it is a level, not behaviour. The
app reports a system drive that is 90 % full, at most once a day.

The models relearn at start and every six hours, normally from the last 7 days.

## Settings and data

Open **Settings** (Ctrl+,) to change the sampling interval, retention, detection
sensitivity, alerts and theme. Changes apply immediately. Defaults are in
`config.py`.

The database, models, reports and log are stored in the project folder and are
ignored by git, since they contain the names of programs you run. Set
`SIE_DATA_DIR` to store them elsewhere. Data older than the retention period (30
days by default) is deleted.

## Code layout

```
main.py                 start-up and shutdown
engine.py               background threads; the UI's only link to them
config.py               defaults and stored settings
monitor/collector.py    reads the system (psutil, nvidia-smi)
database/db_manager.py  SQLite storage
analysis/               detection, root cause, forecasts, health, alerts
reports/                PDF report
ui/                     one module per tab, plus dialogs, widgets and theme
tests/                  pytest suite
```

Run the tests with `python -m pytest`.
