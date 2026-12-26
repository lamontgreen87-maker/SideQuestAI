import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from sciencebot_recurring_shard_failure_in_grav import calculate_ratio

def test_positive_inputs():
    assert math.isclose(calculate_ratio(1.0, 2.0), 0.5)

def test_zero_blueshift():
    result = calculate_ratio(0.0, 1.0)
    assert math.isnan(result)

def test_negative_decay():
    result = calculate_ratio(1.0, -1.0)
    assert math.isnan(result)

def test_non_finite_blueshift():
    result = calculate_ratio(math.inf, 2.0)
    assert math.isnan(result)

def test_non_finite_decay():
    result = calculate_ratio(1.0, math.nan)
    assert math.isnan(result)
