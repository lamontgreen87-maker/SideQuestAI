import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_06c8568f7fb8
from lawrence_06c8568f7fb8 import *  # noqa: F401,F403
import pytest

def test_compute_sec2_out_normal_values():
    assert math.isfinite(compute_sec2_out(6000.0, 100.0)) == True

def test_compute_sec2_out_edge_case_0_teff():
    assert math.isnan(compute_sec2_out(0.0, 100.0)) == False

def test_compute_sec2_out_edge_case_nan_teff():
    assert math.isfinite(compute_sec2_out(math.nan, 100.0)) == True
