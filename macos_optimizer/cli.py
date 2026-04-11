#!/usr/bin/env python3
"""
main.py -- ML Performance Optimizer -- Main Daemon
Orchestrates: collector -> features -> ML inference -> decision -> autonomy gate -> action

Run:
    python -m macos_optimizer.cli.main            # foreground
    python -m macos_optimizer.cli.main --daemon   # background
    python -m macos_optimizer.cli.main --status   # print current system state + model status
    python -m macos_optimizer.cli.main --train    # force retrain models now
    python -m macos_optimizer.cli.main --stop     # stop a background daemon
"""

import argparse
import datetime
import logging
import logging.handlers
import os
import signal
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

import yaml

# --- Bootstrap paths -----------------------------------------------------------
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from macos_optimizer.core.actions import execute_action
from macos_optimizer.core.autonomy import AutonomyGate
from macos_optimizer.core.collector import log_action, purge_old, snapshot
from macos_optimizer.utils.db import init_db
from macos_optimizer.core.decisions import (CooldownTracker, get_live_state,
                                            phase1_decide, phase2_decide)
from macos_optimizer.core.features import build_live_features
# These are imported here to avoid circular dependencies
from macos_optimizer.core.models.phase1_sklearn import \
    load_models as p1_load_models, \
    predict as p1_predict, \
    train as p1_train
from macos_optimizer.core.models.phase2_rl import (
    RLAgent, bootstrap_from_history, compute_reward, extract_rl_state)

CONFIG_PATH = ROOT / "config.yaml"
PID_FILE = ROOT / "agent.pid"

# --- Config loader -------------------------------------------------------------


def load_config() -> dict:
    """Loads the YAML configuration file."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(cfg: dict):
    """Sets up logging for the agent."""
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO"), logging.INFO)
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    handler = logging.handlers.RotatingFileHandler(
        ROOT / log_cfg.get("log_file", "logs/agent.log"),
        maxBytes=log_cfg.get("max_bytes", 10_485_760),
        backupCount=log_cfg.get("backup_count", 3),
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    logging.basicConfig(level=level, handlers=[handler, console])


logger = logging.getLogger("agent")


# --- Status report -------------------------------------------------------------


def print_status(conn: sqlite3.Connection):
    """Prints a status report of the agent."""
    _, _, meta = p1_load_models()

    row = conn.execute(
        "SELECT ram_pct, swap_used_gb, cpu_pct FROM snapshots ORDER BY ts DESC LIMIT 1"
    ).fetchone()
    n = conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
    a = conn.execute("SELECT COUNT(*) FROM actions_log").fetchone()[0]

    print("\n+------------------------------------------+")
    print("|       ML Optimizer - Status              |")
    print("+------------------------------------------+")

    if row:
        print(f"  RAM:      {row[0]:.1f}%")
        print(f"  Swap:     {row[1]:.2f} GB")
        print(f"  CPU:      {row[2]:.1f}%")

    print(f"\n  Snapshots in DB:  {n:,}")
    print(f"  Actions logged:   {a}")

    if meta:
        trained = datetime.datetime.fromtimestamp(meta.get("trained_at", 0))
        print(f"\n  Phase 1 model trained: {trained.strftime('%Y-%m-%d %H:%M')}")
        print(f"  Trained on: {meta.get('n_samples', 0):,} samples")
        print(f"  Regressor MAE:  {meta.get('reg_mae', 0):.2f}% RAM")
        print(f"  Classifier AUC: {meta.get('clf_auc', 0):.3f}")
    else:
        print("\n  Phase 1 model: NOT TRAINED YET")
        needed = 100
        print(
            f"  Need {max(0, needed - n)} more snapshots ({max(0, needed - n) * 5}s of collection)"
        )

    rl_path = ROOT / "models" / "rl_policy.pt"
    if rl_path.exists():
        print("\n  Phase 2 RL: ACTIVE")
    else:
        print("\n  Phase 2 RL: not yet activated")
    print()


# --- Core agent loop -----------------------------------------------------------


class Agent:
    """The core agent class."""

    def __init__(self, cfg: dict, conn: sqlite3.Connection):
        self.cfg = cfg
        self.conn = conn
        self.cooldowns = CooldownTracker()
        self.gate = AutonomyGate()
        self.reg = None
        self.clf = None
        self.rl_agent = None
        self._last_retrain = 0
        self._last_config = 0
        self._prev_disk = None
        self._prev_net = None
        self._purge_tick = 0
        self._running = True

        signal.signal(signal.SIGTERM, self._handle_stop)
        signal.signal(signal.SIGINT, self._handle_stop)

    def _handle_stop(self, signum, _frame):
        logger.info("Received signal %s -- shutting down.", signum)
        self._running = False

    def _reload_config_if_needed(self):
        mtime = CONFIG_PATH.stat().st_mtime
        if mtime != self._last_config:
            self.cfg = load_config()
            self._last_config = mtime
            logger.info("Config reloaded.")

    def _retrain_if_due(self):
        interval = self.cfg.get("training", {}).get("retrain_interval_s", 3600)
        if time.time() - self._last_retrain < interval:
            return
        ok, meta = p1_train(self.conn)
        if ok:
            self.reg, self.clf, _ = p1_load_models()
            logger.info(
                "Retrained. MAE=%.2f%% AUC=%.3f",
                meta.get("reg_mae", 0),
                meta.get("clf_auc", 0),
            )

            # Attempt RL bootstrap
            rl_enabled = self.cfg.get("rl", {}).get("enabled", True)
            if rl_enabled and self.rl_agent is None:
                self._try_init_rl()

        self._last_retrain = time.time()

    def _try_init_rl(self):
        try:
            agent = RLAgent(lr=self.cfg.get("rl", {}).get("learning_rate", 1e-3))
            bootstrap_from_history(self.conn, agent)
            self.rl_agent = agent
            logger.info("RL agent initialised.")
        except RuntimeError as e:
            logger.info("RL not available: %s", e)

    def _maybe_rl_update(
        self, _: str, context: dict, approved: bool, __: Optional[str]
    ):
        """Provide reward signal to RL agent after each action."""
        if self.rl_agent is None:
            return
        row = self.conn.execute(
            "SELECT ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, "
            "cpu_pct, cpu_freq_mhz, disk_read_mb, disk_write_mb, "
            "net_sent_mb, net_recv_mb, processes "
            "FROM snapshots ORDER BY ts DESC LIMIT 1"
        ).fetchone()
        if not row:
            return
        state_after = extract_rl_state(row)
        ram_before = context.get("ram_pct", state_after[0] * 100)
        swap_before = context.get("swap_gb", state_after[1] * 8)
        reward_context = {
            "ram_pct_before": ram_before,
            "ram_pct_after": state_after[0] * 100,
            "swap_gb_before": swap_before,
            "swap_gb_after": state_after[1] * 8,
            "action_idx": context.get("rl_action_idx", 0),
            "user_approved": approved,
        }
        reward = compute_reward(reward_context)
        self.rl_agent.record_reward(reward)
        self.rl_agent.update()

    def step(self):
        """Single agent tick."""
        # 1. Collect snapshot
        _, self._prev_disk, self._prev_net = snapshot(
            self.conn, self._prev_disk, self._prev_net
        )

        self._purge_tick += 1
        if self._purge_tick >= 720:
            purge_old(self.conn)
            self._purge_tick = 0

        # 2. Reload config + retrain
        self._reload_config_if_needed()
        self._retrain_if_due()

        # 3. Need models
        if self.reg is None or self.clf is None:
            self.reg, self.clf, _ = p1_load_models()
            if self.reg is None:
                return  # not trained yet

        # 4. Build features
        features = build_live_features(self.conn)
        if features is None:
            return

        # 5. Predict
        prediction = p1_predict(self.reg, self.clf, features)

        # 6. Get live state
        state = get_live_state(self.conn)
        if not state:
            return

        # 7. Decide -- use RL if ready, else Phase 1
        if self.rl_agent and self.rl_agent.is_ready():
            row = self.conn.execute(
                "SELECT ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, "
                "cpu_pct, cpu_freq_mhz, disk_read_mb, disk_write_mb, "
                "net_sent_mb, net_recv_mb, processes "
                "FROM snapshots ORDER BY ts DESC LIMIT 1"
            ).fetchone()
            rl_state = extract_rl_state(row)
            action, context = phase2_decide(self.rl_agent, rl_state, state)
        else:
            action, context = phase1_decide(prediction, state)

        if not action:
            return

        # 8. Cooldown check
        if not self.cooldowns.is_ready(action):
            logger.debug("Action '%s' in cooldown -- skipping", action)
            return

        # 9. Autonomy gate
        approved = self.gate.evaluate(action, context)
        log_action(self.conn, action, context, approved)

        if not approved:
            return

        # 10. Execute
        outcome = execute_action(action, context)
        self.cooldowns.mark(action)

        # 11. RL reward
        self._maybe_rl_update(action, context, approved, outcome)

        logger.info(
            "[%s] RAM=%.0f%% spike=%.0f%% -> %s -> %s",
            prediction["severity"].upper(),
            state["ram_pct"],
            prediction["spike_prob"] * 100,
            action,
            outcome,
        )

    def run(self):
        """Runs the agent's main loop."""
        interval = self.cfg.get("collector", {}).get("sample_interval_s", 5)
        logger.info(
            "Agent started. Sample interval: %ss. PID: %s", interval, os.getpid()
        )
        while self._running:
            try:
                self.step()
            except (IOError, OSError, sqlite3.Error) as e:
                logger.error("Step error: %s", e, exc_info=True)
            time.sleep(interval)
        logger.info("Agent stopped cleanly.")


# -- CLI -----------------------------------------------------------------------


def main():
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(description="ML Performance Optimizer Agent")
    parser.add_argument("--daemon", action="store_true", help="Run in background")
    parser.add_argument("--status", action="store_true", help="Show current status")
    parser.add_argument("--train", action="store_true", help="Force retrain models now")
    parser.add_argument("--stop", action="store_true", help="Stop background daemon")
    args = parser.parse_args()

    cfg = load_config()
    setup_logging(cfg)
    conn = init_db()

    if args.status:
        print_status(conn)
        return

    if args.train:
        ok, meta = p1_train(conn)
        if ok:
            print(
                f"OK: Trained on {meta['n_samples']} samples. "
                f"MAE={meta['reg_mae']:.2f}% RAM AUC={meta['clf_auc']:.3f}"
            )
        else:
            print(f"FAILED: Training failed: {meta}")
        return

    if args.stop:
        if PID_FILE.exists():
            with open(PID_FILE, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            try:
                pid = int(raw)
            except ValueError:
                print(f"Corrupt PID file (content: {raw!r}). Removing.")
                PID_FILE.unlink()
                return
            # Verify the PID actually belongs to a Python/agent process
            try:
                import psutil as _ps
                proc = _ps.Process(pid)
                if "python" not in (proc.name() or "").lower():
                    print(
                        f"PID {pid} is not a Python process "
                        f"(found: {proc.name()!r}). Stale PID file removed."
                    )
                    PID_FILE.unlink()
                    return
            except (ImportError, _ps.NoSuchProcess):
                # psutil unavailable or process already gone
                PID_FILE.unlink(missing_ok=True)
                print(f"Process {pid} not found. Stale PID file removed.")
                return
            os.kill(pid, signal.SIGTERM)
            PID_FILE.unlink()
            print(f"Sent SIGTERM to pid {pid}")
        else:
            print("No daemon PID file found.")
        return

    if args.daemon:
        # Double-fork daemonise
        if os.fork() > 0:
            sys.exit(0)
        os.setsid()
        if os.fork() > 0:
            sys.exit(0)
        # Redirect stdio
        with open(os.devnull, "w", encoding="utf-8") as dn:
            os.dup2(dn.fileno(), sys.stdin.fileno())
        with open(
            os.open(str(PID_FILE), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(str(os.getpid()))
        logger.info("Daemonised. PID=%s written to %s", os.getpid(), PID_FILE)

    agent = Agent(cfg, conn)
    agent.run()


if __name__ == "__main__":
    main()
