import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_7c2d3cad4941
from lawrence_7c2d3cad4941 import *  # noqa: F401,F403
import math
import pytest

def test_lawrence_7c2d3cad4941_normal_values():
    assert abs(compute_fluctuation_theorem(0.5) - (0.5 * (0.25 + math.sqrt(4 - 0.25)))) < 1e-6

def test_lawrence_7c2d3cad4941_zero_input():
    assert abs(compute_fluctuation_theorem(0) - (0.5 * (0 + math.sqrt(4 - 0)))) < 1e-6

def test_lawrence_7c2d3cad4941_nan_input():
    with pytest.raises(ValueError):
        compute_fluctuation_theorem(float('nan'))
