import pytest
import sqlite3
from macos_optimizer.utils.migrations import run_migrations

@pytest.fixture
def db_conn():
    """In-memory database fixture with migrations applied."""
    conn = sqlite3.connect(":memory:")
    run_migrations(conn)
    yield conn
    conn.close()
