import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from lawrence_3a275241dbb9 import lawrence_tension, math

def test_lawrence_tension_normal():
    rho = 1e-6
    v = 0.1 * math.sqrt(1 - 1e-6)
    B = 1e-3
    T = lawrence_tension(rho, v, B)
    assert math.isfinite(T) and T > 0, "Tension must be positive and finite"

def test_lawrence_tension_zero_rho():
    with pytest.raises(ValueError):
        lawrence_tension(0.0, 0.1 * math.sqrt(1 - 1e-6), 1e-3)

def test_lawrence_tension_negative_v():
    with pytest.raises(ValueError):
        lawrence_tension(1e-6, -0.1, 1e-3)

def test_lawrence_tension_nan_rho():
    with pytest.raises(ValueError):
        lawrence_tension(float('nan'), 0.1 * math.sqrt(1 - 1e-6), 1e-3)

def test_lawrence_tension_inf_B():
    with pytest.raises(ValueError):
        lawrence_tension(1e-6, 0.1 * math.sqrt(1 - 1e-6), float('inf'))
