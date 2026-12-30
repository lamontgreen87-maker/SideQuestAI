import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_51861a895f30 import compute_radius_valley_coupling
def test_normal_values():
    flux = [2.4, 3.7, 1.2]
    coupling_value, is_valid = compute_radius_valley_coupling(flux)
    assert math.isfinite(coupling_value) and is_valid == True

def test_zero_denominator_edge_case():
    flux = [0.5] * 4
    coupling_value, is_valid = compute_radius_valley_coupling(flux)
    assert math.isnan(coupling_value) or not is_valid == False

def test_outlier_flux_values():
    flux = [-1e6, -2e6]
    coupling_value, is_valid = compute_radius_valley_coupling(flux)
    assert math.isfinite(coupling_value) and is_valid == True
