import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from sciencebot_recurring_shard_failure_in_type import compute_shard_failure_rate

def test_compute_shard_failure_rate():
    # Normal values
    assert math.isclose(compute_shard_failure_rate(0.5, 10.0), 5.0)
    # Edge cases
    with pytest.raises(ValueError):
        compute_shard_failure_rate(float('nan'), 10.0)
    with pytest.raises(ValueError):
        compute_shard_failure_rate(0.5, float('inf'))
    # Analytical property (alpha * tau_c should be non-negative for physical parameters)
    assert compute_shard_failure_rate(0.0, 1.0) == 0.0
