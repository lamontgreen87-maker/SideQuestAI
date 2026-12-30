import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_2b01bacf5e7a import calculate_seismic_velocity

def test_normal_values():
    assert abs(calculate_seismic_velocity(4.3, 890) - math.sqrt(4.3 / 890)) < 1e-6

def test_zero_density_edge_case():
    with pytest.raises(ValueError):
        calculate_seismic_velocity(5.2, 0.0)

def test_negative_input_error():
    with pytest.raises(ValueError):
        calculate_seismic_velocity(-3.4, -789)
