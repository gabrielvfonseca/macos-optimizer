import json
import time
from macos_optimizer.core.decisions import get_live_state, phase1_decide, CooldownTracker

def test_get_live_state(db_conn):
    # Insert a snapshot
    db_conn.execute("INSERT INTO snapshots (ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, cpu_pct, processes) VALUES (?,?,?,?,?,?,?)",
                   (time.time(), 8.0, 50.0, 1.0, 10.0, 25.0, json.dumps([{"name":"python", "tag":"ai_ml", "rss_mb": 500}])))
    db_conn.commit()
    
    state = get_live_state(db_conn)
    assert state is not None
    assert state["ram_pct"] == 50.0
    assert state["ai_procs"] == 1
    assert state["ai_rss_mb"] == 500

def test_phase1_decide_critical():
    prediction = {"ram_pred_pct": 95.0, "spike_prob": 0.9, "severity": "critical", "spike_certain": True, "spike_likely": True}
    state = {"ram_pct": 92.0, "swap_gb": 3.0, "ram_trend": 1.0, "idle_ai_procs": []}
    
    action, context = phase1_decide(prediction, state)
    assert action == "kill_idle_proc"
    assert "critical" in context["reason"]

def test_phase1_decide_no_action():
    prediction = {"ram_pred_pct": 40.0, "spike_prob": 0.1, "severity": "low", "spike_certain": False, "spike_likely": False}
    state = {"ram_pct": 30.0, "swap_gb": 0.0, "ram_trend": 0.0, "idle_ai_procs": []}
    
    action, context = phase1_decide(prediction, state)
    assert action is None

def test_cooldown_tracker():
    tracker = CooldownTracker()
    action = "notify_user"
    
    assert tracker.is_ready(action) is True
    tracker.mark(action)
    assert tracker.is_ready(action) is False
    
    # Mock time to skip cooldown (default 60s for notify_user)
    import time
    original_time = time.time
    try:
        class MockTime:
            def __init__(self, t): self.t = t
            def __call__(self): return self.t
        
        # Advance time by 61 seconds
        import macos_optimizer.core.decisions
        macos_optimizer.core.decisions.time.time = MockTime(time.time() + 61)
        assert tracker.is_ready(action) is True
    finally:
        macos_optimizer.core.decisions.time.time = original_time
