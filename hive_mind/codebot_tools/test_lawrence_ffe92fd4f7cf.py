import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
import lawrence_ffe92fd4f7cf
from lawrence_ffe92fd4f7cf import *  # noqa: F401,F403
# test_lawrence_ffe92fd4f7cf.py
import math, pytest
def test_normal_case():
    exp = lyapunov_exponent(1.61803, 0.1)
    assert math.isclose(exp, -0.5 * (1.61803 ** 2) + 1.61803 * 0.1), "Normal case failed"
def test_zero_beta():
    exp = lyapunov_exponent(1.61803, 0)
    assert math.isclose(exp, -0.5 * (1.61803 ** 2)), "Zero beta failed"
def test_nan_input():
    with pytest.raises(ValueError):
        lyapunov_exponent(float('nan'), 0.1)
def test_inf_input():
    with pytest.raises(ValueError):
        lyapunov_exponent(float('inf'), 0.1)
