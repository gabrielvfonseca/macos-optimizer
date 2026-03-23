from macos_optimizer.core.autonomy import AutonomyGate

def test_autonomy_gate_auto_action(mocker):
    gate = AutonomyGate()
    # renice_ai_procs is AUTO if RAM > 75
    context = {"ram_pct": 80, "all_procs": [], "idle_ai_procs": []}
    assert gate.evaluate("renice_ai_procs", context) is True

def test_autonomy_gate_ask_action_approved(mocker):
    mock_ask = mocker.patch("macos_optimizer.core.autonomy.ask_user", return_value=True)
    mocker.patch("macos_optimizer.core.autonomy._is_quiet_hours", return_value=False)
    gate = AutonomyGate()
    context = {"ram_pct": 90, "swap_gb": 2.0, "reason": "test", "idle_ai_procs": []}
    
    assert gate.evaluate("kill_idle_proc", context) is True
    mock_ask.assert_called_once()

def test_autonomy_gate_ask_action_denied(mocker):
    mock_ask = mocker.patch("macos_optimizer.core.autonomy.ask_user", return_value=False)
    mocker.patch("macos_optimizer.core.autonomy._is_quiet_hours", return_value=False)
    gate = AutonomyGate()
    context = {"ram_pct": 90, "swap_gb": 2.0, "reason": "test", "idle_ai_procs": []}
    
    assert gate.evaluate("kill_idle_proc", context) is False

def test_autonomy_gate_whitelisted(mocker):
    gate = AutonomyGate()
    # "code" is whitelisted
    context = {
        "all_procs": [{"name": "code"}],
        "idle_ai_procs": [{"name": "code"}]
    }
    assert gate.evaluate("kill_idle_proc", context) is False
