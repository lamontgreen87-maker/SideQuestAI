import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from lawrence_2ee38bc3ba4e import compute_lawrence_tension

def test_normal_values():
    assert abs(compute_lawrence_tension(1.5) - 3.0) < 1e-9

def test_zero_mass():
    assert abs(compute_lawrence_tension(0.0) - 0.0) == 0.0

def test_negative_mass():
    with pytest.raises(ValueError):
        compute_lawrence_tension(-1.5)

def test_nan_input():
    with pytest.raises(ValueError):
        compute_lawrence_tension(float('nan'))

def test_inf_input():
    with pytest.raises(ValueError):
        compute_lawrence_tension(float('inf'))
