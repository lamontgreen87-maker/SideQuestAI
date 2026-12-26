import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# test_lawrence_45bdd99ef97a.py
import math, pytest
from lawrence_45bdd99ef97a import eta_rad
def test_eta_positive():
    m1 = 30.0
    m2 = 30.0
    assert eta_rad(m1, m2) == (m1 * m2) / ((m1 + m2) ** 2)
def test_eta_zero_mass():
    m1 = 0.0
    m2 = 50.0
    result = eta_rad(m1, m2)
    assert math.isnan(result), f"Expected NaN for non-positive mass: {result}"
def test_eta_negative_mass():
    m1 = -30.0
    m2 = 70.0
    result = eta_rad(m1, m2)
    assert math.isnan(result), f"Expected NaN for negative mass: {result}"
def test_eta_nan_input():
    m1 = float('nan')
    m2 = 50.0
    result = eta_rad(m1, m2)
    assert math.isnan(result), f"Expected NaN for non-finite input: {result}"
def test_eta_boundary_small_masses():
    m1 = 0.5
    m2 = 0.7
    expected = (m1 * m2) / ((m1 + m2) ** 2)
    assert eta_rad(m1, m2) == expected
def test_eta_boundary_large_masses():
    m1 = 1e9
    m2 = 5e8
    expected = (m1 * m2) / ((m1 + m2) ** 2)
    assert eta_rad(m1, m2) == expected
