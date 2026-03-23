"""
math.py -- Math utility functions
"""
import numpy as np


def linear_slope(arr: np.ndarray) -> float:
    """Calculates the linear slope of an array."""
    if len(arr) < 2:
        return 0.0
    x = np.arange(len(arr), dtype=float)
    coeffs = np.polyfit(x, arr, 1)
    return float(coeffs[0])
