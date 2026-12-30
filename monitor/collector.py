"""System metrics collection (psutil + optional nvidia-smi)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import psutil

import config

logger = logging.getLogger("system_insight_engine")

_MB = 1024 * 1024
_GB = 1024 ** 3


def system_drive() -> str:
    """Mount point of the OS drive.

    On Windows ``"/"`` means "the drive of the current directory", so the
    reported disk would change with where the app was started from.
    """
    if os.name == "nt":
        return os.environ.get("SystemDrive", "C:") + "\\"
    return "/"


class SystemMonitor:
    """Collects one sample of system performance data at a time."""

    def __init__(self) -> None:
        self._cpu_count = psutil.cpu_count(logical=True) or 1
        self._nvidia_smi = shutil.which("nvidia-smi")
        self._drive = system_drive()
        # psutil reports CPU use *since the previous call*; prime it.
        psutil.cpu_percent(interval=None)
        self.collect_processes()

    def collect_metrics(self) -> Dict:
        """Return a dict with the current system metrics.

        ``processes`` holds per-application totals, largest memory first.
        """
        cpu_percent = psutil.cpu_percent(interval=None)
        processes, process_count = self.collect_processes()
        top = processes[0] if processes else None
        gpu_percent, gpu_memory_mb, gpu_name = self._read_gpu()

        return {
            "timestamp": datetime.now().isoformat(),
            "cpu_percent": cpu_percent,
            "ram_percent": psutil.virtual_memory().percent,
            "disk_percent": psutil.disk_usage(self._drive).percent,
            "disk_partitions": self._read_partitions(),
            "process_count": process_count,
            "top_process_name": top["name"] if top else None,
            "top_process_memory_mb": top["memory_mb"] if top else None,
            "gpu_percent": gpu_percent,
            "gpu_memory_mb": gpu_memory_mb,
            "gpu_name": gpu_name,
            "processes": processes,
        }

    def collect_processes(self) -> Tuple[List[Dict], int]:
        """Return (per-application totals, number of processes).

        Processes sharing a name are summed, since browsers and similar apps
        spread their work over many of them.  CPU is a share of the whole
        machine (0-100), matching Task Manager.
        """
        apps: Dict[str, Dict] = {}
        count = 0
        for proc in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent"]):
            info = proc.info
            count += 1
            if info["pid"] == 0:  # "System Idle Process" is unused CPU time
                continue
            name = info["name"] or "unknown"
            app = apps.setdefault(
                name, {"name": name, "memory_mb": 0.0, "cpu_percent": 0.0, "count": 0})
            # Fields are None for processes we may not inspect.
            if info["memory_info"] is not None:
                app["memory_mb"] += info["memory_info"].rss / _MB
            app["cpu_percent"] += (info["cpu_percent"] or 0.0) / self._cpu_count
            app["count"] += 1
        ordered = sorted(apps.values(), key=lambda a: a["memory_mb"], reverse=True)
        return ordered, count

    @staticmethod
    def _read_partitions() -> List[Dict]:
        partitions = []
        for part in psutil.disk_partitions(all=False):
            if "cdrom" in part.opts or not part.fstype:
                continue
            try:
                usage = psutil.disk_usage(part.mountpoint)
            except OSError:
                continue
            partitions.append({
                "mountpoint": part.mountpoint,
                "total_gb": usage.total / _GB,
                "used_gb": usage.used / _GB,
                "free_gb": usage.free / _GB,
                "percent": usage.percent,
            })
        return partitions

    def _read_gpu(self) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        """Query the first NVIDIA GPU; all None when unavailable or disabled."""
        nothing = (None, None, None)
        if not self._nvidia_smi or not config.ENABLE_GPU_MONITORING:
            return nothing
        try:
            result = subprocess.run(
                [self._nvidia_smi,
                 "--query-gpu=utilization.gpu,memory.used,name",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3,
                # Without this a console window flashes up on every sample
                # when the app runs under pythonw.
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.debug("nvidia-smi failed: %s", exc)
            return nothing
        if result.returncode != 0 or not result.stdout.strip():
            return nothing
        parts = [p.strip() for p in result.stdout.strip().splitlines()[0].split(",", 2)]
        if len(parts) < 3:
            return nothing

        def number(text: str) -> Optional[float]:
            try:
                return float(text)
            except ValueError:  # "[N/A]" on some models
                return None

        return number(parts[0]), number(parts[1]), parts[2] or None


__all__ = ["SystemMonitor", "system_drive"]
