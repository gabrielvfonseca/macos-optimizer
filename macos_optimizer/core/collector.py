"""
collector.py -- System metrics sampling daemon
Samples every SAMPLE_INTERVAL seconds and stores to SQLite ring buffer.
Keeps last RETENTION_DAYS days of data, auto-purges older records.
"""

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import psutil
from macos_optimizer.utils.db import DB_PATH, init_db

# -- Config -------------------------------------------------------------------
SAMPLE_INTERVAL = 5  # seconds between snapshots
RETENTION_DAYS = 7  # days of data to keep

logger = logging.getLogger(__name__)

# -- AI/ML process keywords for tagging ---------------------------------------
AI_KEYWORDS = [
    "python",
    "python3",
    "ollama",
    "llama",
    "mlx",
    "mlx_lm",
    "stable",
    "diffusion",
    "whisper",
    "torch",
    "tensorflow",
    "jupyter",
    "ipython",
    "huggingface",
    "transformers",
]
BUILD_KEYWORDS = ["node", "npm", "webpack", "vite", "tsc", "cargo", "make", "cmake"]
IDE_KEYWORDS = ["cursor", "code", "pycharm", "idea", "xcode", "vim", "nvim", "emacs"]


def get_process_tag(name: str) -> str:
    """Tags a process name as 'ai_ml', 'build', 'ide', or 'other'."""
    n = name.lower()
    if any(k in n for k in AI_KEYWORDS):
        return "ai_ml"
    if any(k in n for k in BUILD_KEYWORDS):
        return "build"
    if any(k in n for k in IDE_KEYWORDS):
        return "ide"
    return "other"


def _get_io_deltas(
    prev_disk: Optional[Any], prev_net: Optional[Any]
) -> Tuple[
    Optional[float], Optional[float], Optional[float], Optional[float], Any, Any
]:
    """Calculate disk and network I/O deltas since the last snapshot."""
    disk_read_mb, disk_write_mb, net_sent_mb, net_recv_mb = None, None, None, None
    try:
        disk = psutil.disk_io_counters()
        if prev_disk:
            disk_read_mb = round((disk.read_bytes - prev_disk.read_bytes) / 1e6, 3)
            disk_write_mb = round((disk.write_bytes - prev_disk.write_bytes) / 1e6, 3)
    except (FileNotFoundError, RuntimeError):
        disk = None

    try:
        net = psutil.net_io_counters()
        if prev_net:
            net_sent_mb = round((net.bytes_sent - prev_net.bytes_sent) / 1e6, 3)
            net_recv_mb = round((net.bytes_recv - prev_net.bytes_recv) / 1e6, 3)
    except (FileNotFoundError, RuntimeError):
        net = None

    return disk_read_mb, disk_write_mb, net_sent_mb, net_recv_mb, disk, net


def snapshot(
    conn: sqlite3.Connection, prev_disk=None, prev_net=None
) -> Tuple[float, Any, Any]:
    """Take a single system snapshot and persist it."""
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    cpu = psutil.cpu_percent(interval=None)
    cpu_freq = None
    try:
        freq = psutil.cpu_freq()
        if freq:
            cpu_freq = round(freq.current, 1)
    except (FileNotFoundError, RuntimeError):
        pass

    (
        disk_read_mb,
        disk_write_mb,
        net_sent_mb,
        net_recv_mb,
        current_disk,
        current_net,
    ) = _get_io_deltas(prev_disk, prev_net)

    # Per-process snapshot
    procs = []
    for p in psutil.process_iter(
        ["pid", "name", "memory_info", "cpu_percent", "status", "create_time"]
    ):
        try:
            mi = p.info["memory_info"]
            procs.append(
                {
                    "pid": p.info["pid"],
                    "name": p.info["name"],
                    "tag": get_process_tag(p.info["name"]),
                    "rss_mb": round(mi.rss / 1e6, 2),
                    "vms_mb": round(mi.vms / 1e6, 2),
                    "cpu": round(p.info["cpu_percent"], 1),
                    "status": p.info["status"],
                    "age_s": round(time.time() - p.info["create_time"], 0),
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    ts = time.time()
    conn.execute(
        """INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            ts,
            round(vm.used / 1e9, 4),
            round(vm.percent, 2),
            round(sw.used / 1e9, 4),
            round(sw.percent, 2),
            round(cpu, 2),
            cpu_freq,
            disk_read_mb,
            disk_write_mb,
            net_sent_mb,
            net_recv_mb,
            json.dumps(procs),
        ),
    )
    conn.commit()
    return ts, current_disk, current_net


def purge_old(conn: sqlite3.Connection):
    """Purges snapshots older than RETENTION_DAYS from the database."""
    cutoff = time.time() - RETENTION_DAYS * 86400
    deleted = conn.execute("DELETE FROM snapshots WHERE ts < ?", (cutoff,)).rowcount
    conn.commit()
    if deleted:
        logger.info("Purged %d old snapshots (retention=%dd)", deleted, RETENTION_DAYS)


def log_action(
    conn: sqlite3.Connection,
    action: str,
    context: Dict,
    approved: bool,
    outcome: str = "",
):
    """Logs a taken (or rejected) action to the database."""
    conn.execute(
        "INSERT OR REPLACE INTO actions_log VALUES (?,?,?,?,?)",
        (time.time(), action, json.dumps(context), int(approved), outcome),
    )
    conn.commit()


def run_collector(db_conn: sqlite3.Connection):
    """Run as standalone collector loop."""
    prev_disk = prev_net = None
    purge_counter = 0
    logger.info(
        "Collector started -- sampling every %ss, DB: %s", SAMPLE_INTERVAL, DB_PATH
    )
    while True:
        try:
            _, prev_disk, prev_net = snapshot(db_conn, prev_disk, prev_net)
            purge_counter += 1
            if purge_counter >= 720:  # purge every hour
                purge_old(db_conn)
                purge_counter = 0
        except (IOError, OSError, sqlite3.Error) as e:
            logger.error("Snapshot error: %s", e)
        time.sleep(SAMPLE_INTERVAL)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    connection = init_db()
    run_collector(connection)
