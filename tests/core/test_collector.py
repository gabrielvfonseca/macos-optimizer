import json
from unittest.mock import MagicMock
from macos_optimizer.core.collector import snapshot, purge_old, get_process_tag

def test_get_process_tag():
    assert get_process_tag("python3") == "ai_ml"
    assert get_process_tag("npm") == "build"
    assert get_process_tag("code") == "ide"
    assert get_process_tag("unknown_proc") == "other"

def test_snapshot(db_conn, mocker):
    # Mock psutil
    mock_vm = MagicMock(used=8e9, percent=50.0)
    mock_sw = MagicMock(used=1e9, percent=10.0)
    mocker.patch("psutil.virtual_memory", return_value=mock_vm)
    mocker.patch("psutil.swap_memory", return_value=mock_sw)
    mocker.patch("psutil.cpu_percent", return_value=25.0)
    mocker.patch("psutil.cpu_freq", return_value=MagicMock(current=3200))
    
    # Mock process iterator
    mock_proc = MagicMock()
    mock_proc.info = {
        "pid": 123,
        "name": "python",
        "memory_info": MagicMock(rss=500e6, vms=1e9),
        "cpu_percent": 5.0,
        "status": "running",
        "create_time": 1000000.0
    }
    mocker.patch("psutil.process_iter", return_value=[mock_proc])
    mocker.patch("time.time", return_value=2000000.0)

    ts, _, _ = snapshot(db_conn)
    
    assert ts == 2000000.0
    row = db_conn.execute("SELECT ram_pct, cpu_pct, processes FROM snapshots").fetchone()
    assert row[0] == 50.0
    assert row[1] == 25.0
    procs = json.loads(row[2])
    assert procs[0]["name"] == "python"
    assert procs[0]["tag"] == "ai_ml"

def test_purge_old(db_conn, mocker):
    # Insert old and new records
    mocker.patch("time.time", return_value=3000000.0)
    db_conn.execute("INSERT INTO snapshots (ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, cpu_pct, processes) VALUES (?,?,?,?,?,?,?)",
                   (1000000.0, 1, 10, 1, 10, 10, "[]"))
    db_conn.execute("INSERT INTO snapshots (ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, cpu_pct, processes) VALUES (?,?,?,?,?,?,?)",
                   (2900000.0, 1, 10, 1, 10, 10, "[]"))
    db_conn.commit()
    
    # Retention is 7 days (604800s)
    # 3000000 - 1000000 = 2000000 (> 604800) -> should be purged
    # 3000000 - 2900000 = 100000   (< 604800) -> should stay
    
    purge_old(db_conn)
    
    count = db_conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
    assert count == 1
    remaining_ts = db_conn.execute("SELECT ts FROM snapshots").fetchone()[0]
    assert remaining_ts == 2900000.0
