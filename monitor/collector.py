import psutil
import time
import logging
from datetime import datetime
import subprocess

logger = logging.getLogger("system_insight_engine")


class SystemMonitor:
    """Collects system performance metrics using psutil."""
    
    def collect_metrics(self):
        """
        Collect current system metrics.
        
        Returns:
            dict: Dictionary containing system metrics
        """
        # Get CPU percentage (non-blocking; first call after boot may return 0.0)
        cpu_percent = psutil.cpu_percent(interval=None)
        
        # Get RAM percentage
        ram_percent = psutil.virtual_memory().percent
        
        # Get disk usage percentage (root drive)
        try:
            disk_percent = psutil.disk_usage('/').percent
        except Exception:
            # Fallback for Windows where '/' may not resolve
            disk_percent = psutil.disk_usage('C:\\').percent

        # Collect all physical partitions for the UI
        disk_partitions = []
        try:
            for part in psutil.disk_partitions(all=False):
                # Skip optical/network/snap drives
                if 'cdrom' in part.opts or part.fstype == '':
                    continue
                try:
                    usage = psutil.disk_usage(part.mountpoint)
                    disk_partitions.append({
                        'mountpoint': part.mountpoint,
                        'device': part.device,
                        'fstype': part.fstype,
                        'total_gb': usage.total / (1024 ** 3),
                        'used_gb': usage.used / (1024 ** 3),
                        'free_gb': usage.free / (1024 ** 3),
                        'percent': usage.percent,
                    })
                except (PermissionError, OSError):
                    continue
        except Exception:
            pass
        
        # Get total number of running processes
        process_count = len(psutil.pids())
        
        # Find the process using the most memory
        top_process_name = None
        top_process_memory_mb = 0.0
        
        try:
            processes = []
            for proc in psutil.process_iter(['name', 'memory_info']):
                try:
                    processes.append(proc)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            
            if processes:
                top_process = max(processes, key=lambda p: p.info['memory_info'].rss)
                top_process_name = top_process.info['name']
                top_process_memory_mb = top_process.info['memory_info'].rss / (1024 * 1024)
        except Exception:
            pass
        
        # GPU metrics via nvidia-smi (optional)
        gpu_percent = None
        gpu_memory_mb = None
        gpu_name = None

        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,name",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )

            if proc.returncode == 0 and proc.stdout:
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(',', 2)]
                if len(parts) >= 3:
                    try:
                        gpu_percent = float(parts[0])
                    except Exception:
                        gpu_percent = None
                    try:
                        gpu_memory_mb = float(parts[1])
                    except Exception:
                        gpu_memory_mb = None
                    gpu_name = parts[2] if parts[2] else None
        except Exception:
            gpu_percent = None
            gpu_memory_mb = None
            gpu_name = None
        
        return {
            'timestamp': datetime.now().isoformat(),
            'cpu_percent': cpu_percent,
            'ram_percent': ram_percent,
            'disk_percent': disk_percent,
            'disk_partitions': disk_partitions,
            'process_count': process_count,
            'top_process_name': top_process_name,
            'top_process_memory_mb': top_process_memory_mb,
            'gpu_percent': gpu_percent,
            'gpu_memory_mb': gpu_memory_mb,
            'gpu_name': gpu_name
        }
    
    def start_monitoring(self, interval_seconds, database_manager):
        """
        Start continuous monitoring loop.
        
        Args:
            interval_seconds: Time between metric collections
            database_manager: DatabaseManager instance to store metrics
        """
        logger.info("Starting system monitoring (interval: %ds)", interval_seconds)
        
        # Lazy import to avoid circular dependency
        from analysis.process_baseline import update_baselines

        sample_counter = 0

        try:
            while True:
                metrics = self.collect_metrics()
                
                database_manager.insert_metrics(
                    timestamp=metrics['timestamp'],
                    cpu_percent=metrics['cpu_percent'],
                    ram_percent=metrics['ram_percent'],
                    disk_percent=metrics['disk_percent'],
                    process_count=metrics['process_count'],
                    top_process_name=metrics['top_process_name'],
                    top_process_memory_mb=metrics['top_process_memory_mb'],
                    gpu_percent=metrics.get('gpu_percent'),
                    gpu_memory_mb=metrics.get('gpu_memory_mb'),
                    gpu_name=metrics.get('gpu_name')
                )

                # Update process baselines every 6th sample (~30 s at 5 s interval)
                sample_counter += 1
                if sample_counter % 6 == 0:
                    try:
                        update_baselines(database_manager, top_n=10)
                    except Exception as exc:
                        logger.debug("Process baseline update failed: %s", exc)
                
                logger.debug("Metrics collected at %s", metrics['timestamp'])
                time.sleep(interval_seconds)
                
        except KeyboardInterrupt:
            logger.info("Monitoring stopped.")
