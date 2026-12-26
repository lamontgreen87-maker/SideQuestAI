import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_f4b5c61f7277 import mu_dist

def test_mu_dist_normal():
    d = 40.0
    expected = 5 * math.log10(d) + 25
    assert abs(mu_dist(d) - expected) < 1e-9, 'Normal value failed'

def test_mu_dist_edge_zero():
    with pytest.raises(ValueError):
        mu_dist(0.0)

def test_mu_dist_negative_value():
    with pytest.raises(ValueError):
        mu_dist(-5.0)

def test_mu_dist_nan_input():
    with pytest.raises(ValueError):
        mu_dist(math.nan)

def test_mu_dist_inf_input():
    with pytest.raises(ValueError):
        mu_dist(float('inf'))
