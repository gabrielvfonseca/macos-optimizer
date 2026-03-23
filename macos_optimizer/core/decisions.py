"""
decisions.py -- Maps ML predictions -> concrete action recommendations.
Handles both Phase 1 (sklearn) and Phase 2 (RL) decision paths.
"""

import json
import logging
import sqlite3
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# -- Live system state helpers -------------------------------------------------


def get_live_state(conn: sqlite3.Connection) -> Optional[Dict]:
    """Return most recent snapshot as a structured dict."""
    row = conn.execute(
        "SELECT ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, "
        "cpu_pct, processes FROM snapshots ORDER BY ts DESC LIMIT 1"
    ).fetchone()
    if not row:
        return None

    try:
        procs = json.loads(row[6])
    except (json.JSONDecodeError, TypeError):
        procs = []

    ai_procs = [p for p in procs if p.get("tag") == "ai_ml"]
    build_procs = [p for p in procs if p.get("tag") == "build"]
    total_rss = sum(p.get("rss_mb", 0) for p in procs)
    ai_rss = sum(p.get("rss_mb", 0) for p in ai_procs)

    # Idle AI processes: status=sleeping, age > 10 min, low cpu
    idle_ai = [
        p
        for p in ai_procs
        if p.get("status") in ("sleeping", "idle")
        and p.get("age_s", 0) > 600
        and p.get("cpu", 0) < 1.0
    ]

    # RAM trend over last 60s (12 x 5s)
    recent = conn.execute(
        "SELECT ram_pct FROM snapshots ORDER BY ts DESC LIMIT 12"
    ).fetchall()
    ram_vals = [r[0] for r in recent]
    ram_trend = float(ram_vals[0] - ram_vals[-1]) if len(ram_vals) >= 2 else 0.0

    return {
        "ts": row[0],
        "ram_pct": row[2],
        "ram_used_gb": row[1],
        "swap_gb": row[3],
        "swap_pct": row[4],
        "cpu_pct": row[5],
        "ai_procs": len(ai_procs),
        "build_procs": len(build_procs),
        "ai_rss_mb": ai_rss,
        "total_rss_mb": total_rss,
        "idle_ai_procs": idle_ai,
        "ram_trend": ram_trend,
        "hour": time.localtime().tm_hour,
        "all_procs": procs,
    }


# -- Phase 1: Rule-augmented ML decisions ------------------------------------


def phase1_decide(prediction: Dict, state: Dict) -> Tuple[Optional[str], Dict]:
    """
    Map Phase 1 predictions + live state -> (action_name, context).
    Returns (None, {}) if no action needed.
    """
    ram = state["ram_pct"]
    swap = state["swap_gb"]
    trend = state["ram_trend"]
    pred_r = prediction["ram_pred_pct"]
    prob = prediction["spike_prob"]
    sev = prediction["severity"]

    action = None
    context = {**state, "prediction": prediction}

    # -- Critical: swap heavy + RAM near ceiling -------------------------------
    if ram > 90 and swap > 2.0:
        action = "kill_idle_proc"
        context["reason"] = f"RAM={ram:.0f}%, swap={swap:.1f}GB -- critical"

    # -- High certainty spike incoming -----------------------------------------
    elif prediction["spike_certain"] and pred_r > 85:
        if state["idle_ai_procs"]:
            action = "kill_idle_proc"
            context["reason"] = f"Spike certain ({prob:.0%}), idle AI proc found"
        elif swap > 1.0:
            action = "drop_model_cache"
            context["reason"] = f"Spike certain ({prob:.0%}), swap={swap:.1f}GB"
        else:
            action = "renice_ai_procs"
            context["reason"] = f"Spike certain ({prob:.0%}), renicing AI procs"

    # -- Likely spike + rising trend -------------------------------------------
    elif prediction["spike_likely"] and trend > 2.0:
        action = "renice_ai_procs"
        context[
            "reason"
        ] = f"Spike likely ({prob:.0%}), RAM rising {trend:.1f}%/min"

    # -- Swap creeping up ------------------------------------------------------
    elif swap > 0.5 and ram > 75:
        action = "drop_model_cache"
        context["reason"] = f"Swap={swap:.1f}GB, RAM={ram:.0f}%"

    # -- Medium alert: just notify ---------------------------------------------
    elif sev == "medium" and ram > 70:
        action = "notify_user"
        context["reason"] = f"RAM={ram:.0f}%, spike prob {prob:.0%} in 60s"

    return action, context


# -- Phase 2: RL-augmented decisions -----------------------------------------


def phase2_decide(
    rl_agent: Any, rl_state: np.ndarray, state: Dict
) -> Tuple[Optional[str], Dict]:
    """
    Use RL agent to select an action.
    Returns (action_name, context).
    """
    # Inject ram_trend into rl_state
    rl_state[4] = min(state.get("ram_trend", 0.0) / 10.0, 1.0)

    action_idx, action_name = rl_agent.select_action(rl_state, epsilon=0.05)
    context = {
        **state,
        "rl_action_idx": action_idx,
        "reason": f"RL agent (ep={rl_agent.episodes})",
    }

    if action_name == "do_nothing":
        return None, {}

    return action_name, context


# -- Cooldown tracker ----------------------------------------------------------


class CooldownTracker:
    """Prevent the same action from firing too frequently."""

    def __init__(self):
        self._last: Dict[str, float] = {}
        self._cooldowns = {
            "notify_user": 60,
            "renice_ai_procs": 300,
            "drop_model_cache": 600,
            "kill_idle_proc": 300,
            "pause_background_job": 600,
        }

    def is_ready(self, action: str) -> bool:
        """Checks if the cooldown for a given action has passed."""
        cooldown = self._cooldowns.get(action, 60)
        last = self._last.get(action, 0)
        return (time.time() - last) >= cooldown

    def mark(self, action: str):
        """Marks an action as having just been executed."""
        self._last[action] = time.time()
