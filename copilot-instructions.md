# Copilot Instructions

# Copilot Instructions — System Insight Engine

## Project Overview

This project is a local desktop diagnostics application built with Python and PySide6.

Its purpose is to monitor system performance over time, detect unusual behavior using historical data, and present clear explanations to the user through a desktop UI.

The application runs entirely locally and does not use cloud services.

---

## Architecture Rules

Follow this strict modular architecture:

- UI code ONLY goes inside the `ui/` folder
- System monitoring logic ONLY goes inside `monitor/`
- Machine learning and anomaly detection ONLY go inside `analysis/`
- Database logic ONLY goes inside `database/`
- The main entry point is `main.py`

UI code must never directly access system monitoring code. Always use clean interfaces.

---

## Coding Style

Use the following standards:

- Python 3.10+ compatible code
- Object-oriented design where appropriate
- Clear, descriptive variable names
- Avoid one-letter variable names
- Include docstrings for all classes and major functions
- Write readable, maintainable code rather than clever code

---

## UI Guidelines (PySide6)

Use PySide6 for all UI components.

The main window must:
- Use QMainWindow
- Use QTabWidget for navigation
- Have three tabs:
  - Dashboard
  - Timeline
  - Insights

Avoid complex styling or themes. Focus on functionality and clarity.

---

## Data Collection Rules

System metrics collected should include:
- CPU usage percentage
- RAM usage percentage
- Disk usage percentage
- Number of running processes
- Top memory-consuming process

Data must be stored locally using SQLite.

---

## Machine Learning Rules

Anomaly detection should be:
- Unsupervised
- Based on historical baseline
- Implemented using Isolation Forest or similar models

Avoid deep learning or complex neural networks.

---

## Scope Constraints

Do NOT implement:
- Network monitoring
- Security or malware detection
- Cloud services
- User authentication
- Online data syncing

This is strictly a local performance diagnostics tool.

---

## Copilot Behavior Preferences

When generating code:

- Prefer simple, clear implementations
- Avoid unnecessary dependencies
- Generate small modular functions rather than large monolithic ones
- Ask for clarification if architecture decisions are unclear

Focus on maintainability and readability.

