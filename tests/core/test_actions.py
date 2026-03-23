from macos_optimizer.core.actions import execute_action
from unittest.mock import MagicMock

def test_execute_action_notify(mocker):
    mock_notify = mocker.patch("macos_optimizer.core.actions.notify")
    context = {"reason": "test", "ram_pct": 80, "prediction": {"spike_prob": 0.5}}
    
    outcome = execute_action("notify_user", context)
    assert outcome == "notified"
    mock_notify.assert_called_once()

def test_execute_action_kill_proc(mocker):
    mock_kill = mocker.patch("os.kill")
    # Mock psutil to return a process
    mock_proc = MagicMock()
    mock_proc.pid = 456
    mock_proc.name.return_value = "python"
    
    context = {
        "idle_ai_procs": [{"pid": 456, "name": "python", "rss_mb": 1000}]
    }
    
    outcome = execute_action("kill_idle_proc", context)
    assert "Killed idle proc" in outcome
    # Should call SIGTERM (15) and then check (mocked as if it worked)
    mock_kill.assert_any_call(456, 15)

def test_execute_action_unknown():
    assert execute_action("invalid_action", {}) is None
