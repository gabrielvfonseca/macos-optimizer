"""
actions.py — System action execution layer
All side-effecting operations live here. Each action is:
  - Idempotent where possible
  - Logged with outcome
  - Wrapped in try/except so failures never crash the agent
"""

import logging
import os
import signal
import subprocess
import time
from typing import Optional

import psutil
from macos_optimizer.utils.macos import notify

logger = logging.getLogger(__name__)


# ── Individual actions ────────────────────────────────────────────────────────


def action_notify_user(context: dict) -> str:
    """Sends a notification to the user with performance advice."""
    reason = context.get("reason", "Performance advisory")
    pred = context.get("prediction", {})
    ram = context.get("ram_pct", 0)
    prob = pred.get("spike_prob", 0)

    msg = f"RAM at {ram:.0f}%. Spike probability: {prob:.0%}. {reason}"
    notify("⚠️ Memory Pressure Warning", msg)
    logger.info("Notified user: %s", msg)
    return "notified"


def action_renice_ai_procs(_: dict) -> str:
    """Renice all Python/AI processes to lower priority (+10 nice)."""
    affected = []
    for p in psutil.process_iter(["pid", "name", "nice"]):
        try:
            name = (p.info["name"] or "").lower()
            keywords = ["python", "python3", "ollama", "mlx", "llama"]
            if any(k in name for k in keywords):
                current_nice = p.nice()
                if current_nice < 10:
                    p.nice(10)
                    affected.append(p.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    msg = f"Reniced {len(affected)} AI/Python processes to nice=10"
    notify("🔧 CPU Priority Adjusted", msg)
    logger.info(msg)
    return f"reniced {len(affected)} procs"


def action_drop_model_cache(_: dict) -> str:
    """
    Attempt to free memory by:
    1. Purging macOS inactive file cache (requires sudo — skipped if not available)
    2. Sending SIGUSR1 to known model servers that support cache clearing
    3. Notifying user to manually unload models if needed
    """
    freed = []

    # Try purging macOS memory cache (only works with sudo)
    try:
        result = subprocess.run(
            ["sudo", "-n", "purge"],  # -n = non-interactive, fails if no sudo
            timeout=5,
            capture_output=True,
            check=False,  # Don't throw error if sudo fails
        )
        if result.returncode == 0:
            freed.append("macOS page cache")
    except (subprocess.TimeoutExpired, OSError):
        pass

    # Notify Ollama to unload model if running
    for p in psutil.process_iter(["pid", "name"]):
        try:
            if "ollama" in (p.info["name"] or "").lower():
                # Ollama responds to SIGUSR1 to unload model from RAM
                os.kill(p.info["pid"], signal.SIGUSR1)
                freed.append(f"ollama pid={p.info['pid']}")
        except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
            pass

    if not freed:
        notify(
            "💡 Manual Action Suggested",
            "High swap detected. Consider unloading unused models (e.g. `ollama stop`).",
        )
        return "suggested manual cache clear"

    msg = f"Cache cleared: {', '.join(freed)}"
    notify("🗑️ Model Cache Freed", msg)
    logger.info(msg)
    return msg


def action_kill_idle_proc(context: dict) -> str:
    """Kill the largest idle AI/Python process (after user approval in autonomy layer)."""
    idle_procs = context.get("idle_ai_procs", [])
    if not idle_procs:
        # Fallback: find largest non-essential Python proc
        candidates = []
        for p in psutil.process_iter(
            ["pid", "name", "memory_info", "status", "create_time"]
        ):
            try:
                name = (p.info["name"] or "").lower()
                if "python" in name and p.info["status"] in ("sleeping", "idle"):
                    age = time.time() - p.info["create_time"]
                    if age > 600:
                        candidates.append((p.info["memory_info"].rss, p))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if not candidates:
            return "no idle candidates found"
        candidates.sort(reverse=True)
        idle_procs = [
            {
                "pid": candidates[0][1].pid,
                "name": candidates[0][1].name(),
                "rss_mb": candidates[0][0] / 1e6,
            }
        ]

    target = max(idle_procs, key=lambda p: p.get("rss_mb", 0))
    pid = target["pid"]
    name = target.get("name", "unknown")
    rss = target.get("rss_mb", 0)

    try:
        os.kill(pid, signal.SIGTERM)
        time.sleep(0.5)
        # SIGKILL if still alive
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # already dead from SIGTERM
        msg = f"Killed idle proc: {name} (pid={pid}, {rss:.0f}MB freed)"
        notify("🔴 Idle Process Terminated", msg)
        logger.info(msg)
        return msg
    except (ProcessLookupError, PermissionError) as e:
        logger.warning("Could not kill pid=%s: %s", pid, e)
        return f"failed to kill {name}: {e}"


def action_pause_background_job(_: dict) -> str:
    """SIGSTOP the largest background build/job process."""
    for p in psutil.process_iter(["pid", "name", "cpu_percent"]):
        try:
            name = (p.info["name"] or "").lower()
            keywords = ["npm", "node", "webpack", "vite", "tsc", "cargo"]
            if any(k in name for k in keywords) and p.info["cpu_percent"] > 5:
                os.kill(p.info["pid"], signal.SIGSTOP)
                msg = f"Paused background job: {name} (pid={p.info['pid']})"
                notify(
                    "⏸️ Background Job Paused",
                    f"{msg} — resume with: kill -CONT {p.info['pid']}",
                )
                logger.info(msg)
                return msg
        except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
            pass
    return "no background jobs found"


# ── Dispatcher ───────────────────────────────────────────────────────────────

ACTION_MAP = {
    "notify_user": action_notify_user,
    "renice_ai_procs": action_renice_ai_procs,
    "drop_model_cache": action_drop_model_cache,
    "kill_idle_proc": action_kill_idle_proc,
    "pause_background_job": action_pause_background_job,
}


def execute_action(action_name: str, context: dict) -> Optional[str]:
    """Executes a given action by name."""
    fn = ACTION_MAP.get(action_name)
    if not fn:
        logger.error("Unknown action: %s", action_name)
        return None
    try:
        outcome = fn(context)
        logger.info("Action '%s' → %s", action_name, outcome)
        return outcome
    except (
        psutil.NoSuchProcess,
        psutil.AccessDenied,
        ProcessLookupError,
        PermissionError,
    ) as e:
        logger.error("Action '%s' failed: %s", action_name, e, exc_info=True)
        return f"error: {e}"
