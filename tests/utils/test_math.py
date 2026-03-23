import numpy as np
from macos_optimizer.utils.math import linear_slope

def test_linear_slope_upward():
    arr = np.array([1, 2, 3, 4, 5])
    assert linear_slope(arr) == pytest.approx(1.0)

def test_linear_slope_downward():
    arr = np.array([5, 4, 3, 2, 1])
    assert linear_slope(arr) == pytest.approx(-1.0)

def test_linear_slope_flat():
    arr = np.array([2, 2, 2, 2, 2])
    assert linear_slope(arr) == pytest.approx(0.0)

def test_linear_slope_short_array():
    arr = np.array([1])
    assert linear_slope(arr) == 0.0

import pytest
