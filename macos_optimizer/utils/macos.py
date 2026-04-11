"""
macos.py -- macOS-specific utility functions
"""

import logging
import subprocess

logger = logging.getLogger(__name__)


def _sanitize_applescript_string(value: str) -> str:
    """Escape a string for safe interpolation into AppleScript double-quoted literals.

    Prevents command injection by escaping backslashes and double-quotes,
    which are the only characters that can break out of an AppleScript
    double-quoted string.
    """
    return value.replace("\\", "\\\\").replace('"', '\\"')


def notify(title: str, message: str, subtitle: str = "ML Optimizer"):
    """Send a macOS notification via osascript."""
    safe_title = _sanitize_applescript_string(title)
    safe_message = _sanitize_applescript_string(message)
    safe_subtitle = _sanitize_applescript_string(subtitle)
    script = (
        f'display notification "{safe_message}" '
        f'with title "{safe_title}" subtitle "{safe_subtitle}"'
    )
    try:
        subprocess.run(
            ["osascript", "-e", script],
            timeout=5,
            capture_output=True,
            check=True,
            text=True,
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
        logger.warning("Notification failed: %s", e)


def ask_user(title: str, message: str, timeout: int = 15) -> bool:
    """
    Show a macOS dialog asking Allow / Cancel.
    Returns True if user clicks Allow (or timeout treated as cancel).
    """
    safe_title = _sanitize_applescript_string(title)
    safe_message = _sanitize_applescript_string(message)
    safe_timeout = max(1, min(int(timeout), 300))
    script = (
        f'display dialog "{safe_message}" '
        f'with title "{safe_title}" '
        f'buttons {{"Allow", "Cancel"}} '
        f'default button "Cancel" '
        f'giving up after {safe_timeout}'
    )
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            timeout=timeout + 2,
            capture_output=True,
            text=True,
            check=True,
        )
        return "Allow" in result.stdout
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return False
