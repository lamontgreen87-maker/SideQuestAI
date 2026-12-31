import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_530317f796b1 import compute_lawrence_tension

def test_normal_values():
    assert math.isfinite(compute_lawrence_tension(0.5, 1.0)) and abs(float(math.hypot(0.5 - 1.0, 1.0))) > 1e-6

def test_zero_edge_case():
    z_observed = 0.0
    z_expected = 0.0
    result = compute_lawrence_tension(z_observed, z_expected)
    assert math.isfinite(result) and abs(float(math.hypot(0.0 - 0.0, 1.0))) > 1e-6

def test_large_values():
    z_observed = 1e6
    z_expected = 2e6
    result = compute_lawrence_tension(z_observed, z_expected)
    assert math.isfinite(result) and abs(float(math.hypot(1e6 - 2e6, 1.0))) > 1e-6
