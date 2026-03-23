from unittest.mock import MagicMock
from macos_optimizer.utils.macos import notify, ask_user
import subprocess

def test_notify(mocker):
    mock_run = mocker.patch("subprocess.run")
    notify("Title", "Message")
    mock_run.assert_called_once()
    args = mock_run.call_args[0][0]
    assert "osascript" in args
    assert 'display notification "Message"' in args[2]

def test_ask_user_allow(mocker):
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value = MagicMock(stdout="button returned:Allow")
    
    assert ask_user("Title", "Message") is True

def test_ask_user_cancel(mocker):
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value = MagicMock(stdout="button returned:Cancel")
    
    assert ask_user("Title", "Message") is False

def test_ask_user_timeout(mocker):
    mocker.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(["osascript"], 5))
    assert ask_user("Title", "Message") is False
