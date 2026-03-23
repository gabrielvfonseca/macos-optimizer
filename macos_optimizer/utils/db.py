"""
db.py — Database utility functions
"""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "db" / "metrics.db"


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Initializes the SQLite database and creates tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn_ = sqlite3.connect(str(db_path), check_same_thread=False)
    conn_.execute("PRAGMA journal_mode=WAL")
    conn_.execute("PRAGMA synchronous=NORMAL")
    conn_.executescript(
        """
        CREATE TABLE IF NOT EXISTS snapshots (
            ts          REAL    PRIMARY KEY,
            ram_used_gb REAL    NOT NULL,
            ram_pct     REAL    NOT NULL,
            swap_used_gb REAL   NOT NULL,
            swap_pct    REAL    NOT NULL,
            cpu_pct     REAL    NOT NULL,
            cpu_freq_mhz REAL,
            disk_read_mb REAL,
            disk_write_mb REAL,
            net_sent_mb REAL,
            net_recv_mb REAL,
            processes   TEXT    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS actions_log (
            ts          REAL    PRIMARY KEY,
            action      TEXT    NOT NULL,
            context     TEXT    NOT NULL,
            approved    INTEGER NOT NULL,
            outcome     TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_snapshots_ts ON snapshots(ts);
    """
    )
    conn_.commit()
    return conn_
