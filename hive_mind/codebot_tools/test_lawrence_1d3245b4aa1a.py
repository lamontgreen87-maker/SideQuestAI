import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_1d3245b4aa1a import lawrence_1d3245b4aa1a, math

def test_lawrence_1d3245b4aa1a_positive_mass():
    mass = 1.0
    result = lawrence_1d3245b4aa1a(mass)
    assert 'entropy' in result and math.isfinite(result['entropy'])
    assert 'temperature' in result and math.isfinite(result['temperature'])
    assert 'surface_gravity' in result and math.isfinite(result['surface_gravity'])
    assert 'schwarzschild_radius' in result and math.isfinite(result['schwarzschild_radius'])


def test_lawrence_1d3245b4aa1a_negative_mass():
    mass = -1.0
    with pytest.raises(ValueError):
        lawrence_1d3245b4aa1a(mass)


def test_lawrence_1d3245b4aa1a_zero_mass():
    mass = 0.0
    with pytest.raises(ValueError):
        lawrence_1d3245b4aa1a(mass)
