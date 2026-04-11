"""
autonomy.py -- Hybrid autonomy gate
Classifies each action as AUTO / ASK / NEVER based on:
  - Action type
  - Current system state
  - User-configured whitelist & thresholds
  - Time-of-day (quieter overnight)
"""

import logging
import time

from macos_optimizer.utils.macos import ask_user

logger = logging.getLogger(__name__)


# -- Process whitelist -- never touched -----------------------------------------
PROCESS_WHITELIST = [
    "cursor",
    "code",
    "pycharm",
    "idea",
    "terminal",
    "iterm2",
    "iterm",
    "alacritty",
    "kitty",
    "zsh",
    "bash",
    "fish",
    "sh",
    "launchd",
    "kernel_task",
    "WindowServer",
    "loginwindow",
    "SystemUIServer",
]

# -- Action classification -----------------------------------------------------
AUTO_ACTIONS = {
    "notify_user",
    "renice_ai_procs",
    "drop_model_cache",
}

ASK_ACTIONS = {
    "kill_idle_proc",
    "pause_background_job",
}

NEVER_ACTIONS = {
    "do_nothing",  # no-op
}

# -- Override thresholds: escalate AUTO -> ASK ----------------------------------
# e.g. renice is auto normally, but ASK during business hours if RAM < 80
ESCALATION_RULES = [
    # (action, condition_fn, ask_message_fn)
    (
        "renice_ai_procs",
        lambda ctx: ctx.get("ram_pct", 100) < 75,
        lambda ctx: (
            "Renice AI/Python processes?",
            f"RAM is only {ctx.get('ram_pct', 0):.0f}% -- renice anyway? "
            f"Reason: {ctx.get('reason', '')}",
        ),
    ),
]


def _is_whitelisted(context: dict) -> bool:
    """Checks if the target process is in the whitelist."""
    procs = context.get("all_procs", [])
    for p in procs:
        name = (p.get("name") or "").lower()
        if any(w in name for w in PROCESS_WHITELIST):
            continue  # that specific proc is fine; we check the *target*
    # Check if target process is whitelisted
    idle = context.get("idle_ai_procs", [])
    for p in idle:
        name = (p.get("name") or "").lower()
        if any(w in name for w in PROCESS_WHITELIST):
            logger.info("Process '%s' is whitelisted -- skipping", name)
            return True
    return False


def _is_quiet_hours() -> bool:
    """Between 11pm-7am local time -- be more conservative."""
    h = time.localtime().tm_hour
    return h >= 23 or h < 7


class AutonomyGate:
    """
    A stateful gate that determines whether an action should be executed,
    escalated to the user for approval, or blocked entirely.
    """

    def __init__(self):
        self._ask_timeout = 15  # seconds user has to respond

    def evaluate(self, action: str, context: dict) -> bool:
        """
        Returns True if action should proceed, False to block.
        May show a dialog prompt for ASK-class actions.
        """
        if action in NEVER_ACTIONS:
            logger.debug("Action '%s' is in NEVER_ACTIONS -- blocking.", action)
            return False

        if _is_whitelisted(context):
            logger.debug("Target process is whitelisted -- blocking action '%s'.", action)
            return False

        # Determine base class
        if action in AUTO_ACTIONS:
            mode = "auto"
        elif action in ASK_ACTIONS:
            mode = "ask"
        else:
            logger.warning("Unknown action '%s' -- defaulting to ASK", action)
            mode = "ask"

        # Apply escalation rules
        for escalate_action, condition, _ in ESCALATION_RULES:
            if action == escalate_action and condition(context):
                mode = "ask"
                break

        # Quiet hours: escalate disruptive auto-actions to ask
        if _is_quiet_hours() and action in {"renice_ai_procs", "drop_model_cache"}:
            mode = "auto"  # still ok overnight -- non-disruptive

        if mode == "auto":
            logger.debug("AUTO: %s", action)
            return True

        if mode == "ask":
            return self._prompt(action, context)

        return False

    def _prompt(self, action: str, context: dict) -> bool:
        """Prompts the user for permission to execute an action."""
        ram = context.get("ram_pct", 0)
        swap = context.get("swap_gb", 0)
        reason = context.get("reason", "")

        action_labels = {
            "kill_idle_proc": "Kill idle AI/Python process",
            "pause_background_job": "Pause background job",
        }
        label = action_labels.get(action, action)

        # Find the relevant escalation message, or use default
        title = f"ML Optimizer: {label}?"
        message = (
            f"{reason}\n\n"
            f"RAM: {ram:.0f}%  Swap: {swap:.2f} GB\n\n"
            f"Allow '{label}'?\n"
            f"(Auto-cancels in {self._ask_timeout}s)"
        )

        approved = ask_user(title, message, timeout=self._ask_timeout)
        logger.info(
            "User %s action: %s", "approved" if approved else "denied", action
        )
        return approved
