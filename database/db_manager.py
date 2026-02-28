"""
SQLite database manager for System Insight Engine.

Thread-safe: every public method acquires a reentrant lock so the single
connection can be shared across the monitoring thread and the Qt UI thread.
"""

import sqlite3
import time
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional


class DatabaseManager:
    """Manages SQLite database for storing system metrics, anomalies, and
    process baselines."""

    _ROW_KEYS = (
        "id", "timestamp", "cpu_percent", "ram_percent", "disk_percent",
        "process_count", "top_process_name", "top_process_memory_mb",
        "gpu_percent", "gpu_memory_mb", "gpu_name",
    )

    _ANOMALY_KEYS = (
        "id", "timestamp", "anomaly_score", "severity", "description",
        "inserted_at", "status",
    )

    _BASELINE_KEYS = (
        "id", "process_name", "median_memory_mb", "median_cpu_percent",
        "sample_count", "last_seen",
    )

    def __init__(self, db_path: str = "system_metrics.db") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self.connection: Optional[sqlite3.Connection] = None
        self._initialize_database()

    # ------------------------------------------------------------------
    # Initialization & migration
    # ------------------------------------------------------------------

    def _initialize_database(self) -> None:
        """Create / migrate all tables."""
        self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
        cur = self.connection.cursor()

        # --- system_metrics -------------------------------------------
        cur.execute("""
            CREATE TABLE IF NOT EXISTS system_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                cpu_percent REAL NOT NULL,
                ram_percent REAL NOT NULL,
                disk_percent REAL NOT NULL,
                process_count INTEGER NOT NULL,
                top_process_name TEXT,
                top_process_memory_mb REAL,
                gpu_percent REAL,
                gpu_memory_mb REAL,
                gpu_name TEXT
            )
        """)

        # Graceful migration: add GPU columns if missing
        self._add_column_if_missing(cur, "system_metrics", "gpu_percent", "REAL")
        self._add_column_if_missing(cur, "system_metrics", "gpu_memory_mb", "REAL")
        self._add_column_if_missing(cur, "system_metrics", "gpu_name", "TEXT")

        # --- anomalies ------------------------------------------------
        cur.execute("""
            CREATE TABLE IF NOT EXISTS anomalies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                anomaly_score REAL,
                severity TEXT,
                description TEXT,
                inserted_at TEXT
            )
        """)
        self._add_column_if_missing(cur, "anomalies", "anomaly_score", "REAL")
        self._add_column_if_missing(cur, "anomalies", "inserted_at", "TEXT")
        self._add_column_if_missing(cur, "anomalies", "status", "TEXT DEFAULT 'active'")

        # --- process_baselines ----------------------------------------
        cur.execute("""
            CREATE TABLE IF NOT EXISTS process_baselines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                process_name TEXT UNIQUE NOT NULL,
                median_memory_mb REAL,
                median_cpu_percent REAL,
                sample_count INTEGER DEFAULT 0,
                last_seen TEXT
            )
        """)

        # --- Indexes for fast range queries ---
        cur.execute("CREATE INDEX IF NOT EXISTS idx_metrics_ts ON system_metrics(timestamp)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_anomalies_ts ON anomalies(timestamp)")

        self.connection.commit()

    @staticmethod
    def _add_column_if_missing(
        cursor: sqlite3.Cursor, table: str, column: str, col_type: str,
    ) -> None:
        """Add *column* to *table* if it does not already exist."""
        cursor.execute(f"PRAGMA table_info({table})")
        cols = {row[1] for row in cursor.fetchall()}
        if column not in cols:
            try:
                cursor.execute(
                    f"ALTER TABLE {table} ADD COLUMN {column} {col_type}"
                )
            except sqlite3.OperationalError:
                pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _row_to_dict(self, row: tuple, keys: tuple) -> Dict:
        return dict(zip(keys, row))

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """Execute with retry on database-locked errors."""
        for attempt in range(5):
            try:
                cur = self.connection.cursor()  # type: ignore[union-attr]
                cur.execute(sql, params)
                return cur
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() and attempt < 4:
                    time.sleep(0.05 * (attempt + 1))
                else:
                    raise
        raise sqlite3.OperationalError("database is locked after retries")

    # ------------------------------------------------------------------
    # system_metrics CRUD
    # ------------------------------------------------------------------

    def insert_metrics(
        self,
        timestamp: str,
        cpu_percent: float,
        ram_percent: float,
        disk_percent: float,
        process_count: int,
        top_process_name: Optional[str],
        top_process_memory_mb: Optional[float],
        gpu_percent: Optional[float] = None,
        gpu_memory_mb: Optional[float] = None,
        gpu_name: Optional[str] = None,
    ) -> None:
        """Insert a metrics row."""
        with self._lock:
            self._exec(
                """INSERT INTO system_metrics
                   (timestamp, cpu_percent, ram_percent, disk_percent,
                    process_count, top_process_name, top_process_memory_mb,
                    gpu_percent, gpu_memory_mb, gpu_name)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (timestamp, cpu_percent, ram_percent, disk_percent,
                 process_count, top_process_name, top_process_memory_mb,
                 gpu_percent, gpu_memory_mb, gpu_name),
            )
            self.connection.commit()  # type: ignore[union-attr]

    def get_latest_metrics(self) -> Optional[Dict]:
        """Return the single most recent metrics row, or ``None``."""
        with self._lock:
            cur = self._exec(
                """SELECT id, timestamp, cpu_percent, ram_percent, disk_percent,
                          process_count, top_process_name, top_process_memory_mb,
                          gpu_percent, gpu_memory_mb, gpu_name
                   FROM system_metrics ORDER BY id DESC LIMIT 1"""
            )
            row = cur.fetchone()
            return self._row_to_dict(row, self._ROW_KEYS) if row else None

    def get_recent_metrics(self, limit: int = 200) -> List[Dict]:
        """Return the most recent *limit* rows (oldest -> newest)."""
        with self._lock:
            cur = self._exec(
                """SELECT * FROM (
                       SELECT id, timestamp, cpu_percent, ram_percent, disk_percent,
                              process_count, top_process_name, top_process_memory_mb,
                              gpu_percent, gpu_memory_mb, gpu_name
                       FROM system_metrics ORDER BY timestamp DESC LIMIT ?
                   ) sub ORDER BY timestamp ASC""",
                (limit,),
            )
            return [self._row_to_dict(r, self._ROW_KEYS) for r in cur.fetchall()]

    def get_all_metrics(self) -> List[Dict]:
        """Return every metrics row (oldest -> newest)."""
        with self._lock:
            cur = self._exec(
                """SELECT id, timestamp, cpu_percent, ram_percent, disk_percent,
                          process_count, top_process_name, top_process_memory_mb,
                          gpu_percent, gpu_memory_mb, gpu_name
                   FROM system_metrics ORDER BY timestamp ASC"""
            )
            return [self._row_to_dict(r, self._ROW_KEYS) for r in cur.fetchall()]

    def get_metrics_by_timestamp(self, timestamp_iso: str) -> Optional[Dict]:
        """Return the metrics row matching *timestamp_iso* (exact match)."""
        with self._lock:
            cur = self._exec(
                """SELECT id, timestamp, cpu_percent, ram_percent, disk_percent,
                          process_count, top_process_name, top_process_memory_mb,
                          gpu_percent, gpu_memory_mb, gpu_name
                   FROM system_metrics WHERE timestamp = ? LIMIT 1""",
                (timestamp_iso,),
            )
            row = cur.fetchone()
            return self._row_to_dict(row, self._ROW_KEYS) if row else None

    # ------------------------------------------------------------------
    # anomalies CRUD
    # ------------------------------------------------------------------

    def insert_anomaly(
        self,
        timestamp: str,
        anomaly_score: float,
        severity: str,
        description: str,
    ) -> None:
        """Persist an anomaly record."""
        with self._lock:
            self._exec(
                """INSERT INTO anomalies
                   (timestamp, anomaly_score, severity, description, inserted_at)
                   VALUES (?,?,?,?,?)""",
                (timestamp, anomaly_score, severity, description,
                 datetime.now().isoformat()),
            )
            self.connection.commit()  # type: ignore[union-attr]

    def get_recent_anomalies(self, limit: int = 100) -> List[Dict]:
        """Return up to *limit* anomalies (newest first)."""
        with self._lock:
            cur = self._exec(
                """SELECT id, timestamp, anomaly_score, severity, description,
                          inserted_at, COALESCE(status, 'active') as status
                   FROM anomalies ORDER BY timestamp DESC LIMIT ?""",
                (limit,),
            )
            return [self._row_to_dict(r, self._ANOMALY_KEYS) for r in cur.fetchall()]

    def get_anomalies_in_range(self, start_iso: str, end_iso: str) -> List[Dict]:
        """Return anomalies whose timestamp is within [start, end]."""
        with self._lock:
            cur = self._exec(
                """SELECT id, timestamp, anomaly_score, severity, description,
                          inserted_at, COALESCE(status, 'active') as status
                   FROM anomalies
                   WHERE timestamp >= ? AND timestamp <= ?
                   ORDER BY timestamp ASC""",
                (start_iso, end_iso),
            )
            return [self._row_to_dict(r, self._ANOMALY_KEYS) for r in cur.fetchall()]

    def update_anomaly_status(self, anomaly_id: int, status: str) -> None:
        """Update the status of an anomaly (active/acknowledged/snoozed/dismissed)."""
        with self._lock:
            self._exec(
                "UPDATE anomalies SET status = ? WHERE id = ?",
                (status, anomaly_id),
            )
            self.connection.commit()  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # process_baselines CRUD
    # ------------------------------------------------------------------

    def upsert_process_baseline(
        self, process_name: str, memory_mb: float, cpu_percent: float,
    ) -> None:
        """Insert or update a process baseline row using an exponential
        moving average."""
        with self._lock:
            cur = self._exec(
                "SELECT id, median_memory_mb, median_cpu_percent, sample_count "
                "FROM process_baselines WHERE process_name = ?",
                (process_name,),
            )
            row = cur.fetchone()
            now = datetime.now().isoformat()
            if row:
                old_mem = row[1] or 0.0
                old_cpu = row[2] or 0.0
                count = (row[3] or 0) + 1
                alpha = 2.0 / (count + 1)
                new_mem = old_mem + alpha * (memory_mb - old_mem)
                new_cpu = old_cpu + alpha * (cpu_percent - old_cpu)
                self._exec(
                    """UPDATE process_baselines
                       SET median_memory_mb=?, median_cpu_percent=?,
                           sample_count=?, last_seen=?
                       WHERE process_name=?""",
                    (new_mem, new_cpu, count, now, process_name),
                )
            else:
                self._exec(
                    """INSERT INTO process_baselines
                       (process_name, median_memory_mb, median_cpu_percent,
                        sample_count, last_seen)
                       VALUES (?,?,?,1,?)""",
                    (process_name, memory_mb, cpu_percent, now),
                )
            self.connection.commit()  # type: ignore[union-attr]

    def get_process_baseline(self, process_name: str) -> Optional[Dict]:
        """Return the baseline row for *process_name*, or ``None``."""
        with self._lock:
            cur = self._exec(
                """SELECT id, process_name, median_memory_mb, median_cpu_percent,
                          sample_count, last_seen
                   FROM process_baselines WHERE process_name = ?""",
                (process_name,),
            )
            row = cur.fetchone()
            return self._row_to_dict(row, self._BASELINE_KEYS) if row else None

    def get_all_process_baselines(self) -> List[Dict]:
        """Return all process baseline rows."""
        with self._lock:
            cur = self._exec(
                """SELECT id, process_name, median_memory_mb, median_cpu_percent,
                          sample_count, last_seen
                   FROM process_baselines ORDER BY process_name ASC"""
            )
            return [self._row_to_dict(r, self._BASELINE_KEYS) for r in cur.fetchall()]

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def prune_old_data(self, days: int = 30) -> int:
        """Delete metrics and anomaly rows older than *days*. Returns count
        of deleted metrics rows."""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        with self._lock:
            cur = self._exec(
                "DELETE FROM system_metrics WHERE timestamp < ?", (cutoff,)
            )
            deleted = cur.rowcount
            self._exec(
                "DELETE FROM anomalies WHERE timestamp < ?", (cutoff,)
            )
            self.connection.commit()  # type: ignore[union-attr]
            return deleted

    def close(self) -> None:
        """Close the database connection."""
        if self.connection:
            self.connection.close()
            self.connection = None
