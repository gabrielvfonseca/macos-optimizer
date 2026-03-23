"""
migrations.py -- Basic SQL migration runner
"""
import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent.parent.parent / "migrations"


def run_migrations(conn: sqlite3.Connection):
    """Runs all pending SQL migrations."""
    # Create migrations table if it doesn't exist
    conn.execute(
        "CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY, applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    conn.commit()

    # Get applied migrations
    applied = {row[0] for row in conn.execute("SELECT name FROM migrations").fetchall()}

    # Find migration files
    migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))

    for m_file in migration_files:
        if m_file.name not in applied:
            logger.info("Applying migration: %s", m_file.name)
            with open(m_file, "r", encoding="utf-8") as f:
                sql = f.read()
                try:
                    conn.executescript(sql)
                    conn.execute("INSERT INTO migrations (name) VALUES (?)", (m_file.name,))
                    conn.commit()
                except sqlite3.Error as e:
                    logger.error("Failed to apply migration %s: %s", m_file.name, e)
                    conn.rollback()
                    raise
        else:
            logger.debug("Migration already applied: %s", m_file.name)
