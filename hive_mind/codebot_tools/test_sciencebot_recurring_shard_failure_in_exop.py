import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
# test_sciencebot_recurring_shard_failure_in_exop.py
import numpy as np
from sciencebot_recurring_shard_failure_in_exop import calculate_correlation, shuffle_null_distribution

def test_calculate_correlation():
    data = {
        'pl_rade': np.array([1.2, 1.5, 1.8]),
        'pl_bmasse': np.array([0.9, 1.3, 1.7])
    }
    corr = calculate_correlation(data)
    assert isinstance(corr, float), "Output must be a scalar correlation coefficient"

def test_shuffle_null_distribution():
    data = {
        'pl_rade': np.array([1.2, 1.5, 1.8]),
        'pl_bmasse': np.array([0.9, 1.3, 1.7])
    }
    null_dist = shuffle_null_distribution(data)
    assert isinstance(null_dist, np.ndarray), "Output must be a NumPy array"
    assert len(null_dist) == 200, "Null distribution must have exactly 200 samples"

if __name__ == "__main__":
    pytest.main(["-v", __file__])
