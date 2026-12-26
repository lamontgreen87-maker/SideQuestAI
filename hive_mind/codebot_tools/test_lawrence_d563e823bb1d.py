import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
# test_lawrence_d563e823bb1d.py
import math, pytest
from lawrence_d563e823bb1d import compute_mgii_limit

def test_compute_mgii_limit():
    z = 4.7
    sec1_out = 339.1
    limit = compute_mgii_limit(z, sec1_out)
    assert math.isfinite(limit), 'Result must be finite'
    expected = sec1_out * (1 + z) ** 2
    assert abs(limit - expected) < 1e-6, f'Expected {expected}, got {limit}'

@ pytest.mark.parametrize('z', [0.0, 5.0])
def test_compute_mgii_limit_edge_cases(z):
    sec1_out = 339.1
    limit = compute_mgii_limit(z, sec1_out)
    assert math.isfinite(limit), 'Result must be finite'
    expected = sec1_out * (1 + z) ** 2
    assert abs(limit - expected) < 1e-6, f'Expected {expected}, got {limit}'

@ pytest.mark.parametrize('z', [-1.0, float('nan'), float('inf')])
def test_compute_mgii_limit_invalid_input(z):
    sec1_out = 339.1
    with pytest.raises(ValueError) as excinfo:
        compute_mgii_limit(z, sec1_out)
    assert 'Redshift must be a non-negative finite number' in str(excinfo.value)
