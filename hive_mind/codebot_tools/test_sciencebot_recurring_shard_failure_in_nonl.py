import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# test_sciencebot_recurring_shard_failure_in_nonl.py
import pytest
from sciencebot_recurring_shard_failure_in_nonl import compute_omega, math

def test_compute_omega_valid():
    dt = 1.0
    omega = compute_omega(dt)
    assert math.isfinite(omega) and omega > 0, f'Invalid omega for dt={dt} ({omega})'

def test_compute_omega_zero():
    with pytest.raises(ValueError):
        compute_omega(0.0)

def test_compute_omega_negative():
    with pytest.raises(ValueError):
        compute_omega(-1.0)

def test_compute_omega_nan():
    with pytest.raises(ValueError):
        compute_omega(float('nan'))

def test_compute_omega_inf_pos():
    with pytest.raises(ValueError):
        compute_omega(float('inf'))

def test_compute_omega_inf_neg():
    with pytest.raises(ValueError):
        compute_omega(-float('inf'))
