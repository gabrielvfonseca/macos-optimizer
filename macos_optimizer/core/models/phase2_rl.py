"""
models/phase2_rl.py -- Reinforcement Learning policy agent (PyTorch)
Activates after ~2 weeks of data. Bootstraps from Phase 1 history
via behavioural cloning, then trains online with REINFORCE.

State:  6-dim continuous  [ram_pct, swap_gb, cpu_pct, ai_proc_count, ram_trend, hour_norm]
Actions: 6 discrete (mapped to action names in decisions.py)
"""

import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

POLICY_PATH = Path(__file__).parent / "rl_policy.pt"
RL_MIN_EPISODES = 500  # episodes before RL supersedes Phase 1

# -- Lazy torch import (optional dep) -----------------------------------------
try:
    import torch
    from torch import nn, optim
    from torch.distributions import Categorical

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object  # type: ignore
    logger.warning("PyTorch not installed -- Phase 2 RL disabled. pip install torch")

# -- Constants -----------------------------------------------------------------
STATE_DIM = 6
ACTION_DIM = 6
ACTIONS = [
    "do_nothing",
    "notify_user",
    "renice_ai_procs",
    "drop_model_cache",
    "kill_idle_proc",
    "pause_background_job",
]


# -- Policy Network ------------------------------------------------------------
if TORCH_AVAILABLE:

    class PolicyNet(nn.Module):
        """A simple MLP for policy learning."""

        def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden=128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Linear(hidden, action_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Forward pass through the network."""
            logits = self.net(x)
            return torch.softmax(logits, dim=-1)

        def select_action(
            self, state_vec: np.ndarray, epsilon: float = 0.05
        ) -> Tuple[int, Optional[torch.Tensor]]:
            """Epsilon-greedy action selection."""
            if np.random.rand() < epsilon:
                return np.random.randint(ACTION_DIM), None
            with torch.no_grad():
                s = torch.FloatTensor(state_vec).unsqueeze(0)
                probs = self.forward(s).squeeze()
                dist = Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
            return int(action.item()), log_prob
else:
    PolicyNet = object


# -- Reward function -----------------------------------------------------------
def compute_reward(reward_context: Dict) -> float:
    """Computes the reward for a given state transition and action."""
    r = 0.0

    # Penalise high RAM
    r -= max(0, reward_context["ram_pct_after"] - 70.0) * 0.15

    # Penalise any swap
    r -= reward_context["swap_gb_after"] * 3.0

    # Reward improvement
    r += (
        reward_context["ram_pct_before"] - reward_context["ram_pct_after"]
    ) * 0.2
    r += (
        reward_context["swap_gb_before"] - reward_context["swap_gb_after"]
    ) * 1.0

    # Bonus for system staying healthy
    if (
        reward_context["ram_pct_after"] < 70
        and reward_context["swap_gb_after"] < 0.3
    ):
        r += 1.5

    # Penalise aggressive actions when not needed
    if (
        reward_context["action_idx"] in [4, 5]
        and reward_context["ram_pct_before"] < 65
    ):
        r -= 2.0

    # Penalise if user rejected a proposed action
    if reward_context["user_approved"] is False:
        r -= 1.5

    return float(r)


# -- State extraction -----------------------------------------------------------
def extract_rl_state(snapshot_row: tuple) -> np.ndarray:
    """
    Extract compact RL state from a single DB row.
    row: (ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, cpu_pct, ..., processes)
    """
    _, _, ram_pct, swap_gb, _, cpu_pct, *_, procs_json = snapshot_row

    try:
        procs = json.loads(procs_json)
        ai_count = sum(1 for p in procs if p.get("tag") == "ai_ml")
    except (json.JSONDecodeError, TypeError):
        ai_count = 0

    hour_norm = time.localtime().tm_hour / 24.0

    return np.array(
        [
            ram_pct / 100.0,
            min(swap_gb, 8.0) / 8.0,
            cpu_pct / 100.0,
            min(ai_count, 20) / 20.0,
            0.0,  # ram_trend -- filled in by agent
            hour_norm,
        ],
        dtype=np.float32,
    )


# -- Agent ---------------------------------------------------------------------
class RLAgent:
    """A REINFORCE agent for learning a system optimization policy."""

    def __init__(self, lr: float = 1e-3):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for Phase 2 RL")
        self.policy = PolicyNet()
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.log_probs: list = []
        self.rewards: list = []
        self.episodes = 0
        self.gamma = 0.99

        if POLICY_PATH.exists():
            self.load()

    def select_action(self, state: np.ndarray, epsilon: float = 0.05) -> Tuple[int, str]:
        """Selects an action based on the current state."""
        action_idx, log_prob = self.policy.select_action(state, epsilon)
        if log_prob is not None:
            self.log_probs.append(log_prob)
        return action_idx, ACTIONS[action_idx]

    def record_reward(self, reward: float):
        """Records a single reward."""
        self.rewards.append(reward)

    def update(self):
        """REINFORCE policy gradient update at episode end."""
        if not self.log_probs or not self.rewards:
            return

        # Discounted returns
        discounted_return, returns = 0.0, []
        for r in reversed(self.rewards):
            discounted_return = r + self.gamma * discounted_return
            returns.insert(0, discounted_return)

        returns_t = torch.FloatTensor(returns)
        returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        loss = -torch.stack(self.log_probs) * returns_t
        loss = loss.sum()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

        self.log_probs.clear()
        self.rewards.clear()
        self.episodes += 1

        if self.episodes % 100 == 0:
            self.save()
            logger.info("RL policy updated -- episode %d", self.episodes)

    def is_ready(self) -> bool:
        """Checks if the agent has been trained for enough episodes."""
        return self.episodes >= RL_MIN_EPISODES

    def save(self):
        """Saves the policy network state."""
        if not TORCH_AVAILABLE:
            return
        torch.save(
            {
                "state_dict": self.policy.state_dict(),
                "episodes": self.episodes,
            },
            POLICY_PATH,
        )
        # Restrict model file permissions to owner-only (mitigates tampered-pickle attacks)
        os.chmod(POLICY_PATH, 0o600)

    def load(self):
        """Loads the policy network state."""
        if not TORCH_AVAILABLE:
            return
        ckpt = torch.load(POLICY_PATH, map_location="cpu", weights_only=True)
        self.policy.load_state_dict(ckpt["state_dict"])
        self.episodes = ckpt.get("episodes", 0)
        logger.info("RL policy loaded -- %d prior episodes", self.episodes)


# -- Behavioural cloning bootstrap ---------------------------------------------
def bootstrap_from_history(
    conn: sqlite3.Connection, agent: "RLAgent", n_rows: int = 5000
):
    """
    Pre-train RL policy from action log history (imitation learning).
    Uses Phase 1 decisions as expert demonstrations.
    """
    if not TORCH_AVAILABLE:
        return

    rows = conn.execute(
        "SELECT al.context, al.action, al.approved "
        "FROM actions_log al ORDER BY al.ts DESC LIMIT ?",
        (n_rows,),
    ).fetchall()

    if len(rows) < 100:
        logger.info("Not enough action history for behavioural cloning yet.")
        return

    action_to_idx = {a: i for i, a in enumerate(ACTIONS)}
    states, actions = [], []

    for ctx_json, action_name, approved in rows:
        if not approved or action_name not in action_to_idx:
            continue
        try:
            ctx = json.loads(ctx_json)
            state = np.array(
                [
                    ctx.get("ram_pct", 50) / 100.0,
                    min(ctx.get("swap_gb", 0), 8.0) / 8.0,
                    ctx.get("cpu_pct", 30) / 100.0,
                    min(ctx.get("ai_procs", 0), 20) / 20.0,
                    ctx.get("ram_trend", 0) / 10.0,
                    ctx.get("hour", 12) / 24.0,
                ],
                dtype=np.float32,
            )
            states.append(state)
            actions.append(action_to_idx[action_name])
        except (json.JSONDecodeError, TypeError):
            continue

    if len(states) < 50:
        return

    feature_matrix = torch.FloatTensor(np.array(states))
    y = torch.LongTensor(actions)

    criterion = nn.CrossEntropyLoss()
    for _ in range(20):
        logits = agent.policy.net(feature_matrix)
        loss = criterion(logits, y)
        agent.optimizer.zero_grad()
        loss.backward()
        agent.optimizer.step()

    logger.info("Behavioural cloning complete on %d expert demos", len(states))
    agent.save()
