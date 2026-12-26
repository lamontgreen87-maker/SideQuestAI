import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
import math, pytest
from lawrence_06f09dc23363 import lawrence_tension

def test_lawrence_tension_normal():
    L = 10.0
    E = 2e11
    I = 5e-4
    T_max = lawrence_tension(L, E, I)
    assert math.isfinite(T_max) and T_max > 0

def test_lawrence_tension_zero_length():
    L = 0.0
    with pytest.raises(ValueError):
        lawrence_tension(L, 2e11, 5e-4)

def test_lawrence_tension_negative_length():
    L = -10.0
    with pytest.raises(ValueError):
        lawrence_tension(L, 2e11, 5e-4)

def test_lawrence_tension_nan_length():
    L = float('nan')
    with pytest.raises(ValueError):
        lawrence_tension(L, 2e11, 5e-4)

def test_lawrence_tension_zero_modulus():
    E = 0.0
    with pytest.raises(ValueError):
        lawrence_tension(10.0, E, 5e-4)

def test_lawrence_tension_negative_modulus():
    E = -2e11
    with pytest.raises(ValueError):
        lawrence_tension(10.0, E, 5e-4)

def test_lawrence_tension_nan_modulus():
    E = float('nan')
    with pytest.raises(ValueError):
        lawrence_tension(10.0, E, 5e-4)

def test_lawrence_tension_zero_moment_of_area():
    I = 0.0
    with pytest.raises(ValueError):
        lawrence_tension(10.0, 2e11, I)
