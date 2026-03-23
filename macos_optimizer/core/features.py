"""
features.py -- Feature engineering pipeline
Converts raw SQLite snapshots -> numpy feature vectors for ML models.
"""

import json
import logging
import sqlite3
import time
from typing import List, Optional, Tuple

import numpy as np
from macos_optimizer.utils.math import linear_slope

logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------
WINDOW_STEPS = 24  # 24 x 5s = 2 min rolling window
LOOKAHEAD_STEPS = 12  # predict 60s ahead
FEATURE_NAMES = [
    # RAM stats
    "ram_pct_mean",
    "ram_pct_std",
    "ram_pct_max",
    "ram_pct_last",
    "ram_pct_trend",  # linear slope over window
    # Swap stats
    "swap_gb_mean",
    "swap_gb_max",
    "swap_gb_last",
    # CPU stats
    "cpu_pct_mean",
    "cpu_pct_std",
    "cpu_pct_max",
    # Process counts by tag
    "ai_proc_count_mean",
    "build_proc_count_mean",
    # AI/ML process memory
    "ai_rss_total_mean",
    "ai_rss_total_max",
    # Largest single process
    "max_proc_rss_mean",
    # Disk I/O
    "disk_write_mb_mean",
    # Time features
    "hour_sin",
    "hour_cos",
    # Momentum
    "ram_accel",  # second derivative of RAM
]
FEATURE_DIM = len(FEATURE_NAMES)


def _parse_procs(procs_json: str, tag: str) -> Tuple[int, float]:
    """Return (count, total_rss_mb) for processes matching tag."""
    try:
        procs = json.loads(procs_json)
        tagged = [p for p in procs if p.get("tag") == tag]
        count = len(tagged)
        rss = sum(p.get("rss_mb", 0) for p in tagged)
        return count, rss
    except (json.JSONDecodeError, TypeError):
        return 0, 0.0


def _extract_process_features(rows: List[tuple]) -> Tuple[np.ndarray, ...]:
    """Extracts process-related features from raw database rows."""
    ai_counts, ai_rss_vals, build_counts, max_rss_vals = [], [], [], []
    for r in rows:
        ac, ar = _parse_procs(r[11], "ai_ml")
        bc, _ = _parse_procs(r[11], "build")
        try:
            all_procs = json.loads(r[11])
            max_rss = max((p.get("rss_mb", 0) for p in all_procs), default=0)
        except (json.JSONDecodeError, TypeError):
            max_rss = 0
        ai_counts.append(ac)
        ai_rss_vals.append(ar)
        build_counts.append(bc)
        max_rss_vals.append(max_rss)

    return (
        np.array(ai_counts, dtype=float),
        np.array(ai_rss_vals, dtype=float),
        np.array(build_counts, dtype=float),
        np.array(max_rss_vals, dtype=float),
    )


def build_feature_vector(rows: List[tuple]) -> Optional[np.ndarray]:
    """
    Build a single feature vector from a list of raw DB rows.
    rows: list of (ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct,
                   cpu_pct, cpu_freq_mhz, disk_read_mb, disk_write_mb,
                   net_sent_mb, net_recv_mb, processes)
    """
    if len(rows) < WINDOW_STEPS:
        return None

    rows = rows[-WINDOW_STEPS:]

    ram_arr = np.array([r[2] for r in rows], dtype=float)
    swap_arr = np.array([r[3] for r in rows], dtype=float)
    cpu_arr = np.array([r[5] for r in rows], dtype=float)
    disk_w = np.array([r[8] if r[8] is not None else 0.0 for r in rows], dtype=float)

    (
        ai_counts,
        ai_rss_vals,
        build_counts,
        max_rss_vals,
    ) = _extract_process_features(rows)

    # Time cyclical encoding
    current_time = time.localtime()
    hour = current_time.tm_hour + current_time.tm_min / 60
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    # RAM acceleration (2nd derivative)
    ram_accel = 0.0
    if len(ram_arr) >= 3:
        d1 = np.diff(ram_arr)
        ram_accel = float(np.mean(np.diff(d1)))

    feat = np.array(
        [
            float(np.mean(ram_arr)),
            float(np.std(ram_arr)),
            float(np.max(ram_arr)),
            float(ram_arr[-1]),
            linear_slope(ram_arr),
            float(np.mean(swap_arr)),
            float(np.max(swap_arr)),
            float(swap_arr[-1]),
            float(np.mean(cpu_arr)),
            float(np.std(cpu_arr)),
            float(np.max(cpu_arr)),
            float(np.mean(ai_counts)),
            float(np.mean(build_counts)),
            float(np.mean(ai_rss_vals)),
            float(np.max(ai_rss_vals)),
            float(np.mean(max_rss_vals)),
            float(np.mean(disk_w)),
            hour_sin,
            hour_cos,
            ram_accel,
        ],
        dtype=float,
    )

    # Replace NaN/inf with 0
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat


def load_training_data(
    conn: sqlite3.Connection,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns feature_matrix, y_ram (regression target), y_spike (classification target).
    y_spike = 1 if RAM will exceed 80% within LOOKAHEAD_STEPS.
    """
    rows = conn.execute(
        "SELECT ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, "
        "cpu_pct, cpu_freq_mhz, disk_read_mb, disk_write_mb, "
        "net_sent_mb, net_recv_mb, processes "
        "FROM snapshots ORDER BY ts ASC"
    ).fetchall()

    total = len(rows)
    min_rows = WINDOW_STEPS + LOOKAHEAD_STEPS + 1
    if total < min_rows:
        logger.warning(
            "Only %d snapshots -- need %d. Keep collecting.", total, min_rows
        )
        return np.empty((0, FEATURE_DIM)), np.empty(0), np.empty(0)

    feature_matrix, y_ram, y_spike = [], [], []
    for i in range(WINDOW_STEPS, total - LOOKAHEAD_STEPS):
        window = rows[i - WINDOW_STEPS : i]
        feat = build_feature_vector(window)
        if feat is None:
            continue

        future_ram = rows[i + LOOKAHEAD_STEPS][2]  # ram_pct
        feature_matrix.append(feat)
        y_ram.append(future_ram)
        y_spike.append(1 if future_ram > 80.0 else 0)

    logger.info("Built %d training samples from %d snapshots", len(feature_matrix), total)
    return np.array(feature_matrix), np.array(y_ram), np.array(y_spike)


def build_live_features(conn: sqlite3.Connection) -> Optional[np.ndarray]:
    """Pull the most recent WINDOW_STEPS rows and build a live feature vector."""
    rows = conn.execute(
        "SELECT ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, "
        "cpu_pct, cpu_freq_mhz, disk_read_mb, disk_write_mb, "
        "net_sent_mb, net_recv_mb, processes "
        "FROM snapshots ORDER BY ts DESC LIMIT ?",
        (WINDOW_STEPS,),
    ).fetchall()

    if len(rows) < WINDOW_STEPS:
        return None

    return build_feature_vector(list(reversed(rows)))
