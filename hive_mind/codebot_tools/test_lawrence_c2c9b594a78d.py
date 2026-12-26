import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_c2c9b594a78d
from lawrence_c2c9b594a78d import *  # noqa: F401,F403
import math
import pytest

def test_lawrence_tension_normal():
    r = 5.0
    theta = math.pi / 4.0
    expected = (r * math.sin(theta)) / (1 - math.cos(theta))
    assert math.isclose(lawrence_tension(r, theta), expected)

def test_lawrence_tension_zero_theta():
    r = 5.0
    theta = 0.0
    result = lawrence_tension(r, theta)
    # The formula is undefined at theta=0 (denominator goes to zero).
    assert result is None

def test_lawrence_tension_nan_input():
    r = math.nan
    theta = math.pi / 4.0
    result = lawrence_tension(r, theta)
    assert result is None

def test_lawrence_tension_inf_input():
    r = float('inf')
    theta = math.pi / 4.0
    result = lawrence_tension(r, theta)
    assert result is None
