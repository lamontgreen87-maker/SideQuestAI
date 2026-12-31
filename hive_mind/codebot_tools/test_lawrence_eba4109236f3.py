import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_eba4109236f3 import compute_mu_z, hubble_tension

def test_compute_mu_z_normal_values():
    z_val = 0.5
    mu_val, is_finite = compute_mu_z(z_val)
    assert math.isfinite(mu_val) and is_finite

def test_compute_mu_z_edge_case_zero_redshift():
    z_val = 0.0
    mu_val, is_finite = compute_mu_z(z_val)
    assert math.isfinite(mu_val) and is_finite == True

def test_hubble_tension_normal_range_check():
    observed_h0 = 73.5
    expected_low, expected_high = (68.0, 74.0)
    result = hubble_tension(observed_h0, (expected_low, expected_high))
    assert result == True
