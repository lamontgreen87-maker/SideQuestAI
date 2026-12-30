import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_6ea87b7fc208 import compute_gravitational_wave_strain

def test_normal_values():
    assert abs(compute_gravitational_wave_strain(5.0, 3.0) - (math.sqrt(8 * math.pi) / (5 + 3)) ** 2) < 1e-9

def test_edge_case_zero_masses():
    with pytest.raises(ValueError):
        compute_gravitational_wave_strain(0, 0)

def test_negative_mass_values():
    assert abs(compute_gravitational_wave_strain(-5.0, -3.0) - (math.sqrt(8 * math.pi) / (-5 + -3)) ** 2) < 1e-9

def test_zero_and_positive_masses():
    assert abs(compute_gravitational_wave_strain(0, 5.0) - (math.sqrt(8 * math.pi) / (0 + 5)) ** 2) < 1e-9
