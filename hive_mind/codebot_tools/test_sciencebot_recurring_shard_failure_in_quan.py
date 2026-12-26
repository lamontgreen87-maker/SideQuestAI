import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest, math
from sciencebot_recurring_shard_failure_in_quan import compute_propagation_speed

@pytest.mark.parametrize('beta,delta', [
    (0.1, 0.2),
    (0.5, 1.0),
    (1.0, 4.0)
])
def test_positive_values(beta, delta):
    v = compute_propagation_speed(beta, delta)
    assert math.isfinite(v) and v > 0

def test_zero_beta():
    v = compute_propagation_speed(0.0, 1.0)
    assert v is None

def test_negative_delta():
    v = compute_propagation_speed(1.0, -1.0)
    assert v is None
