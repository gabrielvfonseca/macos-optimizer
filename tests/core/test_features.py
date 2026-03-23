import numpy as np
import json
from macos_optimizer.core.features import build_feature_vector, load_training_data, WINDOW_STEPS

def test_build_feature_vector_insufficient_data():
    rows = [(i, 1.0, 10.0, 0.5, 5.0, 20.0, 3000, 0, 0, 0, 0, "[]") for i in range(5)]
    assert build_feature_vector(rows) is None

def test_build_feature_vector_success(mocker):
    # Create WINDOW_STEPS rows
    rows = []
    for i in range(WINDOW_STEPS):
        rows.append((float(i), 1.0, 10.0 + i, 0.5, 5.0, 20.0, 3000, 0, 0, 0, 0, "[]"))
    
    mocker.patch("time.localtime", return_value=MagicMock(tm_hour=12, tm_min=0))
    
    feat = build_feature_vector(rows)
    assert isinstance(feat, np.ndarray)
    assert len(feat) == 20
    # ram_pct_last should be 10 + 23 = 33
    assert feat[3] == 10.0 + WINDOW_STEPS - 1

def test_load_training_data(db_conn, mocker):
    # Need WINDOW_STEPS + LOOKAHEAD_STEPS + 1 rows
    # 24 + 12 + 1 = 37 rows
    for i in range(40):
        db_conn.execute("INSERT INTO snapshots (ts, ram_used_gb, ram_pct, swap_used_gb, swap_pct, cpu_pct, processes) VALUES (?,?,?,?,?,?,?)",
                       (float(i), 1.0, 10.0, 0.5, 5.0, 20.0, "[]"))
    db_conn.commit()
    
    feature_matrix, y_ram, y_spike = load_training_data(db_conn)
    
    assert len(feature_matrix) > 0
    assert len(feature_matrix) == len(y_ram) == len(y_spike)
    assert feature_matrix.shape[1] == 20

from unittest.mock import MagicMock
