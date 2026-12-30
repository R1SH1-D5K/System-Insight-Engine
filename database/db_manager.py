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
        "inserted_at", "status", "duration_s", "recurrence_count",
        "root_cause_json", "snoozed_until",
    )

    _BASELINE_KEYS = (
        "id", "process_name", "median_memory_mb", "median_cpu_percent",
        "sample_count", "last_seen", "memory_var", "basis",
    )

    _NOTIFICATION_KEYS = (
        "id", "timestamp", "level", "channel", "message", "anomaly_id",
    )

    def __init__(self, db_path=None) -> None:
        if db_path is None:
            from config import DB_PATH
            db_path = DB_PATH
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self.connection: Optional[sqlite3.Connection] = None
        self._initialize_database()

    # ------------------------------------------------------------------
    # Initialization & migration
    # ------------------------------------------------------------------

    def _initialize_database(self) -> None:
        """Create / migrate all tables."""
        self.connection = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10)
        # WAL lets other tools read the file while the app is writing.
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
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
        self._add_column_if_missing(cur, "anomalies", "duration_s", "REAL")
        self._add_column_if_missing(cur, "anomalies", "recurrence_count", "INTEGER DEFAULT 0")
        self._add_column_if_missing(cur, "anomalies", "root_cause_json", "TEXT")
        self._add_column_if_missing(cur, "anomalies", "snoozed_until", "TEXT")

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

        self._add_column_if_missing(cur, "process_baselines", "memory_var", "REAL")
        # 'app' = all processes sharing a name are summed.  Rows without it come
        # from older versions that mixed individual processes; they restart.
        self._add_column_if_missing(cur, "process_baselines", "basis", "TEXT")

        # --- notification_log -----------------------------------------
        cur.execute("""
            CREATE TABLE IF NOT EXISTS notification_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                level TEXT NOT NULL,
                channel TEXT NOT NULL,
                message TEXT,
                anomaly_id INTEGER
            )
        """)

        # --- app_settings (key-value store) ---------------------------
        cur.execute("""
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT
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

    def get_metrics_in_range(self, start_iso: str, end_iso: str) -> List[Dict]:
        """Return metrics rows within [start, end] (oldest -> newest)."""
        with self._lock:
            cur = self._exec(
                f"""SELECT {', '.join(self._ROW_KEYS)} FROM system_metrics
                    WHERE timestamp >= ? AND timestamp <= ?
                    ORDER BY timestamp ASC""",
                (start_iso, end_iso),
            )
            return [self._row_to_dict(r, self._ROW_KEYS) for r in cur.fetchall()]

    def get_metrics_after_id(self, row_id: int) -> List[Dict]:
        """Return rows inserted after *row_id* (oldest -> newest)."""
        with self._lock:
            cur = self._exec(
                f"""SELECT {', '.join(self._ROW_KEYS)} FROM system_metrics
                    WHERE id > ? ORDER BY id ASC""",
                (row_id,),
            )
            return [self._row_to_dict(r, self._ROW_KEYS) for r in cur.fetchall()]

    def get_hourly_disk_usage(self, days: int = 14) -> List[Dict]:
        """Average disk usage per clock hour, covering the *days* before the
        newest sample."""
        latest = self.get_latest_metrics()
        if latest is None:
            return []
        cutoff = (datetime.fromisoformat(latest["timestamp"])
                  - timedelta(days=days)).isoformat()
        with self._lock:
            cur = self._exec(
                """SELECT substr(timestamp, 1, 13) || ':00:00', AVG(disk_percent)
                   FROM system_metrics WHERE timestamp >= ?
                   GROUP BY 1 ORDER BY 1""",
                (cutoff,),
            )
            return [{"timestamp": r[0], "disk_percent": r[1]} for r in cur.fetchall()]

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
        duration_s: float = 0.0,
        recurrence_count: int = 0,
        root_cause_json: str = "",
    ) -> int:
        """Persist an anomaly record. Returns the row id."""
        with self._lock:
            cur = self._exec(
                """INSERT INTO anomalies
                   (timestamp, anomaly_score, severity, description, inserted_at,
                    duration_s, recurrence_count, root_cause_json)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (timestamp, anomaly_score, severity, description,
                 datetime.now().isoformat(), duration_s, recurrence_count,
                 root_cause_json),
            )
            row_id = cur.lastrowid
            self.connection.commit()  # type: ignore[union-attr]
            return row_id

    def get_recent_anomalies(self, limit: int = 100) -> List[Dict]:
        """Return up to *limit* anomalies (newest first)."""
        with self._lock:
            cur = self._exec(
                """SELECT id, timestamp, anomaly_score, severity, description,
                          inserted_at, CASE WHEN status = 'snoozed' AND
                                    COALESCE(snoozed_until, '') <= strftime('%Y-%m-%dT%H:%M:%f', 'now', 'localtime')
                               THEN 'active' ELSE COALESCE(status, 'active') END as status,
                          COALESCE(duration_s, 0) as duration_s,
                          COALESCE(recurrence_count, 0) as recurrence_count,
                          root_cause_json, snoozed_until
                   FROM anomalies ORDER BY timestamp DESC LIMIT ?""",
                (limit,),
            )
            return [self._row_to_dict(r, self._ANOMALY_KEYS) for r in cur.fetchall()]

    def get_anomalies_in_range(self, start_iso: str, end_iso: str) -> List[Dict]:
        """Return anomalies whose timestamp is within [start, end]."""
        with self._lock:
            cur = self._exec(
                """SELECT id, timestamp, anomaly_score, severity, description,
                          inserted_at, CASE WHEN status = 'snoozed' AND
                                    COALESCE(snoozed_until, '') <= strftime('%Y-%m-%dT%H:%M:%f', 'now', 'localtime')
                               THEN 'active' ELSE COALESCE(status, 'active') END as status,
                          COALESCE(duration_s, 0) as duration_s,
                          COALESCE(recurrence_count, 0) as recurrence_count,
                          root_cause_json, snoozed_until
                   FROM anomalies
                   WHERE timestamp >= ? AND timestamp <= ?
                   ORDER BY timestamp ASC""",
                (start_iso, end_iso),
            )
            return [self._row_to_dict(r, self._ANOMALY_KEYS) for r in cur.fetchall()]

    def update_anomaly_status(
        self, anomaly_id: int, status: str, snoozed_until: Optional[str] = None,
    ) -> None:
        """Update the status of an anomaly (active/acknowledged/snoozed/dismissed)."""
        with self._lock:
            self._exec(
                "UPDATE anomalies SET status = ?, snoozed_until = ? WHERE id = ?",
                (status, snoozed_until, anomaly_id),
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

    def update_process_baselines(self, processes: List[Dict]) -> None:
        """Fold one sample of per-application totals into the baselines.

        Mean and variance are exponentially weighted with a floor on the
        weight, so a baseline keeps adapting instead of freezing with age.
        """
        now = datetime.now().isoformat()
        with self._lock:
            for proc in processes:
                row = self._exec(
                    """SELECT median_memory_mb, median_cpu_percent, sample_count,
                              memory_var, basis
                       FROM process_baselines WHERE process_name = ?""",
                    (proc["name"],),
                ).fetchone()
                mem, cpu = proc["memory_mb"], proc["cpu_percent"]
                count, var = 1, 0.0
                if row and row[4] == "app":
                    count = (row[2] or 0) + 1
                    alpha = max(2.0 / (count + 1), 0.005)
                    diff = mem - (row[0] or 0.0)
                    mem = (row[0] or 0.0) + alpha * diff
                    var = (1 - alpha) * ((row[3] or 0.0) + alpha * diff * diff)
                    cpu = (row[1] or 0.0) + alpha * (cpu - (row[1] or 0.0))
                self._exec(
                    """INSERT INTO process_baselines
                       (process_name, median_memory_mb, median_cpu_percent,
                        sample_count, last_seen, memory_var, basis)
                       VALUES (?,?,?,?,?,?,'app')
                       ON CONFLICT(process_name) DO UPDATE SET
                         median_memory_mb=excluded.median_memory_mb,
                         median_cpu_percent=excluded.median_cpu_percent,
                         sample_count=excluded.sample_count,
                         last_seen=excluded.last_seen,
                         memory_var=excluded.memory_var, basis='app'""",
                    (proc["name"], mem, cpu, count, now, var),
                )
            self.connection.commit()  # type: ignore[union-attr]

    def get_process_baseline(self, process_name: str) -> Optional[Dict]:
        """Return the baseline row for *process_name*, or ``None``."""
        with self._lock:
            cur = self._exec(
                """SELECT id, process_name, median_memory_mb, median_cpu_percent,
                          sample_count, last_seen, memory_var, basis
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
                          sample_count, last_seen, memory_var, basis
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
            self._exec(
                "DELETE FROM notification_log WHERE timestamp < ?", (cutoff,)
            )
            self.connection.commit()  # type: ignore[union-attr]
            return deleted

    # ------------------------------------------------------------------
    # Notification log
    # ------------------------------------------------------------------

    def insert_notification(
        self, level: str, channel: str, message: str,
        anomaly_id: Optional[int] = None,
    ) -> None:
        """Log a sent notification."""
        with self._lock:
            self._exec(
                """INSERT INTO notification_log
                   (timestamp, level, channel, message, anomaly_id)
                   VALUES (?,?,?,?,?)""",
                (datetime.now().isoformat(), level, channel, message, anomaly_id),
            )
            self.connection.commit()  # type: ignore[union-attr]

    def get_recent_notifications(self, limit: int = 50) -> List[Dict]:
        """Return recent notification log entries."""
        with self._lock:
            cur = self._exec(
                """SELECT id, timestamp, level, channel, message, anomaly_id
                   FROM notification_log ORDER BY id DESC LIMIT ?""",
                (limit,),
            )
            return [self._row_to_dict(r, self._NOTIFICATION_KEYS) for r in cur.fetchall()]

    # ------------------------------------------------------------------
    # App settings (key-value persistence)
    # ------------------------------------------------------------------

    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Read a setting value by key."""
        with self._lock:
            cur = self._exec(
                "SELECT value FROM app_settings WHERE key = ?", (key,)
            )
            row = cur.fetchone()
            return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        """Upsert a setting value."""
        with self._lock:
            self._exec(
                """INSERT INTO app_settings (key, value) VALUES (?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = ?""",
                (key, value, value),
            )
            self.connection.commit()  # type: ignore[union-attr]

    def get_all_settings(self) -> Dict:
        """Return all settings as a dict."""
        with self._lock:
            cur = self._exec("SELECT key, value FROM app_settings")
            return {row[0]: row[1] for row in cur.fetchall()}

    # ------------------------------------------------------------------
    # Anomaly similarity / recurrence queries
    # ------------------------------------------------------------------

    def count_similar_anomalies(
        self, severity: str, hours: int = 24,
    ) -> int:
        """Count anomalies of the same severity in the last N hours."""
        cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
        with self._lock:
            cur = self._exec(
                """SELECT COUNT(*) FROM anomalies
                   WHERE severity = ? AND timestamp >= ?""",
                (severity, cutoff),
            )
            return cur.fetchone()[0]

    def get_anomaly_frequency(self, hours: int = 24) -> Dict:
        """Return anomaly counts grouped by severity for the last N hours."""
        cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
        with self._lock:
            cur = self._exec(
                """SELECT severity, COUNT(*) as cnt
                   FROM anomalies WHERE timestamp >= ?
                   GROUP BY severity""",
                (cutoff,),
            )
            return {row[0]: row[1] for row in cur.fetchall()}

    def get_hourly_anomaly_pattern(self, days: int = 7) -> List[Dict]:
        """Return anomaly counts per hour-of-day over the last N days.
        Useful for recurring-pattern detection."""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        with self._lock:
            cur = self._exec(
                """SELECT CAST(strftime('%H', timestamp) AS INTEGER) as hour,
                          COUNT(*) as cnt
                   FROM anomalies WHERE timestamp >= ?
                   GROUP BY hour ORDER BY hour""",
                (cutoff,),
            )
            return [{"hour": row[0], "count": row[1]} for row in cur.fetchall()]

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            if self.connection:
                self.connection.close()
                self.connection = None
