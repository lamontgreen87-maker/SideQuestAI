import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_81037a8d1f0a
from lawrence_81037a8d1f0a import *  # noqa: F401,F403
import math
import pytest

def test_normal_value():
    assert compute_control_metric(1.5) == pytest.approx(0.68)

def test_zero_input():
    assert math.isnan(compute_control_metric(0)) or abs(compute_control_metric(0)) < 1e-9

def test_infinite_input():
    assert math.isnan(compute_control_metric(float('inf')))

def test_nan_output():
    assert math.isnan(compute_control_metric(math.nan))
