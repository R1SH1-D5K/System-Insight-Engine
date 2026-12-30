"""
Diagnostic Report Generator — exports a PDF summary of system health.

Uses fpdf2 and matplotlib to build a multi-page report containing:
    - Executive summary with KPI cards
    - Last-24h resource timeline graph
    - Anomaly severity + score distribution graph
    - Detailed anomaly table
    - Root-cause snippets, incidents, forecasts, and system inventory
"""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for off-screen rendering

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

try:
    from fpdf import FPDF
except ImportError:  # pragma: no cover
    FPDF = None  # type: ignore[misc,assignment]

import config
from analysis.root_cause import describe_anomaly

if TYPE_CHECKING:
    from database.db_manager import DatabaseManager

logger = logging.getLogger("system_insight_engine")

_REPORTS_DIR = config.REPORTS_DIR


def _latin1(text) -> str:
    """The built-in PDF fonts only cover Latin-1; replace anything else."""
    text = str(text)
    for char, plain in (("\u2014", "-"), ("\u2013", "-"), ("\u2019", "'"),
                        ("\u2191", "+"), ("\u2193", "-"), ("\u2026", "...")):
        text = text.replace(char, plain)
    return text.encode("latin-1", "replace").decode("latin-1")


class _ReportPDF(FPDF or object):
    """FPDF that accepts any text."""

    def normalize_text(self, text):
        return super().normalize_text(_latin1(text))

_COLORS = {
    "brand": (71, 101, 255),
    "brand_dark": (43, 67, 188),
    "text": (33, 37, 41),
    "muted": (108, 117, 125),
    "line": (224, 224, 224),
    "panel": (246, 248, 252),
    "good": (33, 160, 92),
    "warn": (230, 156, 47),
    "bad": (216, 76, 70),
    "high": (216, 76, 70),
    "medium": (230, 156, 47),
    "low": (201, 168, 31),
}


def _save_timeline_image(rows: List[Dict], path: Path) -> bool:
    """Render a polished 24h CPU/RAM/Disk/GPU timeline and save as PNG."""
    if not rows:
        return False

    times: List[datetime] = []
    cpu, ram, disk, gpu = [], [], [], []
    for r in rows:
        try:
            t = datetime.fromisoformat(r["timestamp"])
        except Exception:
            continue
        if times and (t - times[-1]).total_seconds() > 120:
            # Break the line where the app was not running.
            times.append(times[-1] + timedelta(seconds=1))
            for series in (cpu, ram, disk, gpu):
                series.append(float("nan"))
        times.append(t)
        cpu.append(r.get("cpu_percent") or 0)
        ram.append(r.get("ram_percent") or 0)
        disk.append(r.get("disk_percent") or 0)
        gp = r.get("gpu_percent")
        gpu.append(gp if gp is not None else float("nan"))

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(times, cpu, label="CPU %", linewidth=2.0, color="#3b82f6")
    ax.plot(times, ram, label="RAM %", linewidth=2.0, color="#10b981")
    ax.plot(times, disk, label="Disk %", linewidth=2.0, color="#8b5cf6")
    if any(not (g != g) for g in gpu):  # check for non-nan
        ax.plot(times, gpu, label="GPU %", linewidth=2.0, color="#f97316")

    ax.axhline(75, linestyle="--", linewidth=1.0, color="#f59e0b", alpha=0.8)
    ax.axhline(90, linestyle="--", linewidth=1.0, color="#ef4444", alpha=0.8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylim(0, 100)
    ax.set_ylabel("Usage (%)")
    ax.set_title("Resource Utilization (Last 24 Hours)", fontsize=11, pad=10)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, ncol=4, loc="upper center", frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(str(path), dpi=130)
    plt.close(fig)
    return True


def _save_anomaly_breakdown_image(anomalies: List[Dict], path: Path) -> bool:
    """Render anomaly severity breakdown and score distribution."""
    if not anomalies:
        return False

    severities = [a.get("severity", "Low") for a in anomalies]
    scores = [float(a.get("anomaly_score") or 0.0) for a in anomalies]
    sev_labels = ["High", "Medium", "Low"]
    sev_counts = [severities.count(s) for s in sev_labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))

    colors = ["#ef4444", "#f59e0b", "#eab308"]
    bars = ax1.bar(sev_labels, sev_counts, color=colors, width=0.58)
    ax1.set_title("Severity Mix")
    ax1.set_ylabel("Count")
    ax1.grid(axis="y", alpha=0.22)
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.2, f"{int(h)}",
                 ha="center", va="bottom", fontsize=9)

    ax2.hist(scores, bins=8, color="#4f46e5", alpha=0.85, edgecolor="#312e81")
    ax2.set_title("Anomaly Score Distribution")
    ax2.set_xlabel("Score")
    ax2.set_ylabel("Frequency")
    ax2.grid(alpha=0.22)

    fig.tight_layout()
    fig.savefig(str(path), dpi=130)
    plt.close(fig)
    return True


class DiagnosticReport:
    """Build and export a PDF diagnostic report."""

    def __init__(self, db_manager: "DatabaseManager") -> None:
        if FPDF is None:
            raise ImportError("fpdf2 is required for report generation. pip install fpdf2")
        self.db = db_manager

    @staticmethod
    def _status_color(status: str) -> tuple[int, int, int]:
        s = (status or "").lower()
        if s == "stable":
            return _COLORS["good"]
        if s == "elevated":
            return _COLORS["warn"]
        return _COLORS["bad"]

    @staticmethod
    def _severity_color(severity: str) -> tuple[int, int, int]:
        s = (severity or "").lower()
        if s == "high":
            return _COLORS["high"]
        if s == "medium":
            return _COLORS["medium"]
        return _COLORS["low"]

    def _section_title(self, pdf: "FPDF", title: str) -> None:
        pdf.set_fill_color(*_COLORS["panel"])
        pdf.set_draw_color(*_COLORS["line"])
        pdf.set_line_width(0.2)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(*_COLORS["text"])
        pdf.cell(0, 9, title, border=1, align="L", fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    def _kpi_cards(self, pdf: "FPDF", cards: List[Dict]) -> None:
        if not cards:
            return
        gap = 4
        card_w = (pdf.epw - (len(cards) - 1) * gap) / len(cards)
        y = pdf.get_y()
        h = 24
        for i, card in enumerate(cards):
            x = pdf.l_margin + i * (card_w + gap)
            pdf.set_xy(x, y)
            pdf.set_fill_color(*_COLORS["panel"])
            pdf.set_draw_color(*_COLORS["line"])
            pdf.rect(x, y, card_w, h, style="DF")

            pdf.set_xy(x + 3, y + 3)
            pdf.set_text_color(*_COLORS["muted"])
            pdf.set_font("Helvetica", "", 8)
            pdf.cell(card_w - 6, 4, card.get("label", ""))

            pdf.set_xy(x + 3, y + 9)
            c = card.get("color", _COLORS["text"])
            pdf.set_text_color(*c)
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(card_w - 6, 6, card.get("value", "--"))

            hint = card.get("hint")
            if hint:
                pdf.set_xy(x + 3, y + 17)
                pdf.set_text_color(*_COLORS["muted"])
                pdf.set_font("Helvetica", "", 7)
                pdf.cell(card_w - 6, 4, hint)

        pdf.set_y(y + h + 4)

    @staticmethod
    def _safe_pct(v: Optional[float]) -> str:
        if v is None:
            return "N/A"
        return f"{v:.1f}%"

    @staticmethod
    def _top_metric(rows: List[Dict], key: str) -> float:
        vals = [float(r.get(key) or 0.0) for r in rows]
        return max(vals) if vals else 0.0

    @staticmethod
    def _avg_metric(rows: List[Dict], key: str) -> float:
        vals = [float(r.get(key) or 0.0) for r in rows]
        return (sum(vals) / len(vals)) if vals else 0.0

    def _executive_notes(
        self,
        health_info: Optional[Dict],
        anomalies_hour: List[Dict],
        anomalies_day: List[Dict],
        rows_24h: List[Dict],
    ) -> List[str]:
        notes: List[str] = []

        status = (health_info or {}).get("status", "Unknown")
        score = (health_info or {}).get("health_score", "N/A")
        notes.append(f"Current health status is {status} (score: {score}).")

        notes.append(
            f"Detected {len(anomalies_hour)} anomalies in the last hour and {len(anomalies_day)} in the last 24 hours."
        )

        peak_cpu = self._top_metric(rows_24h, "cpu_percent")
        peak_ram = self._top_metric(rows_24h, "ram_percent")
        peak_gpu = self._top_metric(rows_24h, "gpu_percent")
        notes.append(
            f"24h peaks - CPU {peak_cpu:.1f}%, RAM {peak_ram:.1f}%, GPU {peak_gpu:.1f}%."
        )

        if len(anomalies_hour) >= 4:
            notes.append("Anomaly activity is elevated recently; review Insights for clustered events.")
        elif len(anomalies_hour) == 0:
            notes.append("No anomaly bursts detected in the last hour.")

        return notes

    def generate(self, health_info: Optional[Dict] = None) -> Path:
        """Generate the report and return the path to the PDF file."""
        now = datetime.now()
        filename = f"diagnostic_report_{now.strftime('%Y%m%d_%H%M%S')}.pdf"
        out_path = _REPORTS_DIR / filename

        latest = self.db.get_latest_metrics() or {}
        anomalies = self.db.get_recent_anomalies(limit=80)
        hour_start = (now - timedelta(hours=1)).isoformat()
        day_start = (now - timedelta(hours=24)).isoformat()
        rows_24h = self.db.get_metrics_in_range(day_start, now.isoformat())
        anomalies_hour = self.db.get_anomalies_in_range(hour_start, now.isoformat())
        anomalies_day = self.db.get_anomalies_in_range(day_start, now.isoformat())

        pdf = _ReportPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_title("System Insight Engine - Diagnostic Report")
        pdf.set_author("System Insight Engine")
        pdf.set_creator("System Insight Engine")

        temp_images: List[Path] = []

        # ----- Page 1: Executive summary -----
        pdf.add_page()
        pdf.set_fill_color(*_COLORS["brand"])
        pdf.rect(pdf.l_margin, 12, pdf.epw, 24, style="F")
        pdf.set_xy(pdf.l_margin + 4, 16)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 18)
        pdf.cell(0, 7, "System Insight Engine")
        pdf.set_xy(pdf.l_margin + 4, 25)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 5, f"Diagnostic Report  |  Generated {now.strftime('%Y-%m-%d %H:%M:%S')}")
        pdf.set_y(42)

        status = health_info.get("status", "Unknown") if health_info else "Unknown"
        status_color = self._status_color(status)
        score = health_info.get("health_score", "N/A") if health_info else "N/A"

        self._section_title(pdf, "Executive Summary")
        cards = [
            {
                "label": "Health Score",
                "value": f"{score}",
                "hint": status,
                "color": status_color,
            },
            {
                "label": "Anomalies (1h)",
                "value": str(len(anomalies_hour)),
                "hint": "last hour",
                "color": _COLORS["warn"] if len(anomalies_hour) > 0 else _COLORS["good"],
            },
            {
                "label": "Anomalies (24h)",
                "value": str(len(anomalies_day)),
                "hint": "last 24 hours",
                "color": _COLORS["text"],
            },
            {
                "label": "Top Process",
                "value": str((latest.get("top_process_name") or "N/A"))[:14],
                "hint": f"{(latest.get('top_process_memory_mb') or 0):.0f} MB",
                "color": _COLORS["brand_dark"],
            },
        ]
        self._kpi_cards(pdf, cards)

        metric_cards = [
            {
                "label": "CPU",
                "value": self._safe_pct(latest.get("cpu_percent")),
                "hint": f"avg 24h {self._avg_metric(rows_24h, 'cpu_percent'):.1f}%",
                "color": _COLORS["text"],
            },
            {
                "label": "RAM",
                "value": self._safe_pct(latest.get("ram_percent")),
                "hint": f"avg 24h {self._avg_metric(rows_24h, 'ram_percent'):.1f}%",
                "color": _COLORS["text"],
            },
            {
                "label": "Disk",
                "value": self._safe_pct(latest.get("disk_percent")),
                "hint": f"peak 24h {self._top_metric(rows_24h, 'disk_percent'):.1f}%",
                "color": _COLORS["text"],
            },
            {
                "label": "GPU",
                "value": self._safe_pct(latest.get("gpu_percent")),
                "hint": str(latest.get("gpu_name") or "not available")[:20],
                "color": _COLORS["text"],
            },
        ]
        self._kpi_cards(pdf, metric_cards)

        reason = health_info.get("reason", "system operating normally") if health_info else "Health details unavailable"
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*_COLORS["muted"])
        pdf.multi_cell(0, 5, f"Health reason: {reason}")
        pdf.ln(2)

        notes = self._executive_notes(health_info, anomalies_hour, anomalies_day, rows_24h)
        pdf.set_text_color(*_COLORS["text"])
        pdf.set_font("Helvetica", "", 9)
        for n in notes:
            pdf.cell(0, 5, f"- {n}", new_x="LMARGIN", new_y="NEXT")

        # ----- Page 2: visual analytics -----
        pdf.add_page()
        self._section_title(pdf, "Visual Analytics")

        ts = now.strftime("%Y%m%d_%H%M%S")
        timeline_path = _REPORTS_DIR / f"_timeline_{ts}.png"
        if _save_timeline_image(rows_24h, timeline_path):
            temp_images.append(timeline_path)
            try:
                pdf.image(str(timeline_path), w=pdf.epw)
            except Exception:
                pdf.set_font("Helvetica", "", 9)
                pdf.cell(0, 6, "(timeline graph could not be embedded)", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

        breakdown_path = _REPORTS_DIR / f"_anomaly_breakdown_{ts}.png"
        if _save_anomaly_breakdown_image(anomalies_day, breakdown_path):
            temp_images.append(breakdown_path)
            try:
                pdf.image(str(breakdown_path), w=pdf.epw)
            except Exception:
                pdf.set_font("Helvetica", "", 9)
                pdf.cell(0, 6, "(anomaly breakdown graph could not be embedded)", new_x="LMARGIN", new_y="NEXT")

        # ----- Page 3: anomalies detail -----
        pdf.add_page()
        self._section_title(pdf, f"Recent Anomalies ({len(anomalies)})")

        if anomalies:
            col_w = [10, 42, 18, 20, pdf.epw - 90]

            pdf.set_fill_color(*_COLORS["panel"])
            pdf.set_draw_color(*_COLORS["line"])
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_text_color(*_COLORS["text"])
            headers = ["#", "Timestamp", "Score", "Severity", "Description"]
            for i, h in enumerate(headers):
                pdf.cell(col_w[i], 7, h, border=1, align="L", fill=True)
            pdf.ln()

            pdf.set_font("Helvetica", "", 8)
            for idx, a in enumerate(anomalies[:45], start=1):
                ts_val = (a.get("timestamp") or "")[:19].replace("T", " ")
                score_val = a.get("anomaly_score")
                score_str = f"{score_val:.3f}" if score_val is not None else "N/A"
                sev = a.get("severity") or "Low"
                desc = _latin1(describe_anomaly(a))
                while pdf.get_string_width(desc) > col_w[4] - 3:
                    desc = desc.removesuffix("...")[:-1].rstrip() + "..."

                fill = idx % 2 == 0
                if fill:
                    pdf.set_fill_color(252, 252, 252)
                else:
                    pdf.set_fill_color(255, 255, 255)

                pdf.set_text_color(*_COLORS["text"])
                pdf.cell(col_w[0], 6, str(idx), border=1, fill=fill)
                pdf.cell(col_w[1], 6, ts_val, border=1, fill=fill)
                pdf.cell(col_w[2], 6, score_str, border=1, fill=fill)

                sev_color = self._severity_color(sev)
                pdf.set_text_color(*sev_color)
                pdf.cell(col_w[3], 6, sev, border=1, fill=fill)

                pdf.set_text_color(*_COLORS["text"])
                pdf.cell(col_w[4], 6, desc, border=1, fill=fill)
                pdf.ln()
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(*_COLORS["muted"])
            pdf.cell(0, 6, "No anomalies recorded.", new_x="LMARGIN", new_y="NEXT")

        # ----- Page 4: analytics narrative -----
        pdf.add_page()

        # ----- Root-cause analysis -----
        self._add_root_cause_section(pdf)

        # ----- Incident correlation -----
        self._add_incident_section(pdf, anomalies)

        # ----- Predictive forecasts -----
        self._add_forecast_section(pdf)

        # ----- System info footer -----
        self._add_system_info(pdf)

        # ----- Save -----
        pdf.output(str(out_path))

        for path in temp_images:
            try:
                path.unlink()
            except Exception:
                pass

        logger.info("Diagnostic report saved to %s", out_path)
        return out_path

    def _add_root_cause_section(self, pdf: "FPDF") -> None:
        """Add root-cause contributors for the most recent anomaly."""
        try:
            anomalies = self.db.get_recent_anomalies(limit=5)
            if not anomalies:
                return

            # Use the analysis stored when the anomaly was detected; "normal"
            # may look different today.
            result = json.loads(anomalies[0].get("root_cause_json") or "{}")

            contributors = result.get("contributors", [])
            actions = result.get("actions", [])

            if not contributors and not actions:
                return

            self._section_title(pdf, "Root-Cause Analysis (Latest Anomaly)")
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(*_COLORS["text"])

            for c in contributors:
                metric = c.get("metric", "?")
                z = c.get("z", 0)
                pct = c.get("contribution_pct", 0)
                pdf.cell(0, 5, f"- {metric}: {c.get('value', 0):.1f} (usually {c.get('mean', 0):.1f}), "
                               f"{z:+.1f} std. deviations, {pct:.0f}% of the deviation",
                        new_x="LMARGIN", new_y="NEXT")

            if actions:
                pdf.ln(3)
                pdf.set_font("Helvetica", "B", 10)
                pdf.set_text_color(*_COLORS["text"])
                pdf.cell(0, 6, "Suggested Actions:", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", "", 9)
                for a in actions:
                    pdf.multi_cell(0, 5, f"  - {a}")
                pdf.ln(2)

        except Exception as exc:
            logger.warning("Root-cause section failed: %s", exc)

    def _add_incident_section(self, pdf: "FPDF", anomalies: List[Dict]) -> None:
        """Add incident correlation summary."""
        try:
            from analysis.incident_correlator import correlate_incidents
            incidents = correlate_incidents(anomalies, gap_seconds=120)
            multi = [inc for inc in incidents if inc["count"] > 1]

            if not multi:
                return

            self._section_title(pdf, f"Correlated Incidents ({len(multi)})")
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(*_COLORS["text"])

            for inc in multi[:10]:
                pdf.cell(0, 5, f"- {inc['summary']}", new_x="LMARGIN", new_y="NEXT")
                start = inc.get("start", "")[:19]
                end = inc.get("end", "")[:19]
                pdf.cell(0, 5, f"    Period: {start} to {end}", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

        except Exception as exc:
            logger.warning("Incident section failed: %s", exc)

    def _add_forecast_section(self, pdf: "FPDF") -> None:
        """Add predictive forecast section."""
        try:
            from analysis.predictive import estimate_time_to_threshold, detect_memory_leak

            self._section_title(pdf, "Predictive Forecasts")
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(*_COLORS["text"])

            # Disk forecast
            disk_info = estimate_time_to_threshold(self.db)
            h = disk_info.get("hours_until_threshold")
            if h is not None:
                r2 = disk_info.get("r_squared", 0)
                pdf.cell(0, 5, f"- Disk: ~{h:.1f} hours to {config.DISK_THRESHOLD_PERCENT:.0f}% (R2={r2:.2f})",
                        new_x="LMARGIN", new_y="NEXT")
            else:
                pdf.cell(0, 5, "- Disk: no upward trend detected.",
                        new_x="LMARGIN", new_y="NEXT")

            # Memory leak detection
            rows = self.db.get_recent_metrics(limit=600)
            ram_series = [r.get("ram_percent") or 0 for r in rows]
            mem_info = detect_memory_leak(ram_series)
            if mem_info.get("leak_detected"):
                est = mem_info.get("estimated_hours_to_critical")
                slope = mem_info.get("avg_slope", 0)
                line = f"- Memory leak suspected (slope={slope:.4f}/sample)"
                if est:
                    line += f" ~{est:.1f}h to critical."
                pdf.cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
            else:
                pdf.cell(0, 5, "- Memory: no leak pattern detected.",
                        new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

        except Exception as exc:
            logger.warning("Forecast section failed: %s", exc)

    def _add_system_info(self, pdf: "FPDF") -> None:
        """Add system information footer."""
        try:
            import psutil
            from monitor.collector import system_drive

            self._section_title(pdf, "System Information")
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(*_COLORS["text"])

            pdf.cell(0, 5, f"- Platform: {platform.platform()}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 5, f"- Processor: {platform.processor()}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 5, f"- CPU Cores: {psutil.cpu_count(logical=True)}", new_x="LMARGIN", new_y="NEXT")

            mem = psutil.virtual_memory()
            pdf.cell(0, 5, f"- Total RAM: {mem.total / (1024**3):.1f} GB", new_x="LMARGIN", new_y="NEXT")

            disk = psutil.disk_usage(system_drive())
            pdf.cell(0, 5, f"- Disk Total: {disk.total / (1024**3):.1f} GB", new_x="LMARGIN", new_y="NEXT")

            pdf.cell(0, 5, f"- Python: {platform.python_version()}", new_x="LMARGIN", new_y="NEXT")

        except Exception as exc:
            logger.warning("System info section failed: %s", exc)


__all__ = ["DiagnosticReport"]
