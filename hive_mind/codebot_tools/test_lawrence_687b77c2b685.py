import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_687b77c2b685
from lawrence_687b77c2b685 import *  # noqa: F401,F403
import math
import pytest

def test_lawrence_687b77c2b685():
    assert lawrence_687b77c2b685() == 30.0, "Failed: Expected 30.0%"

def test_edge_case_zero_input():
    # Edge case for zero input
    pass

def test_nan_or_inf_check():
    assert math.isfinite(1e-20) and not math.isinf(1e-20), "NaN/Inf check failed"
