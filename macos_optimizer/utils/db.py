"""
db.py -- Database utility functions
"""
import sqlite3
from pathlib import Path

from macos_optimizer.utils.migrations import run_migrations

DB_PATH = Path(__file__).parent.parent / "db" / "metrics.db"


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Initializes the SQLite database and runs pending migrations."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn_ = sqlite3.connect(str(db_path), check_same_thread=False)
    conn_.execute("PRAGMA journal_mode=WAL")
    conn_.execute("PRAGMA synchronous=NORMAL")

    run_migrations(conn_)

    return conn_
