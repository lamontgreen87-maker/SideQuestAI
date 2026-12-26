import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_b0d2d203ac50 import compute_gap
def test_compute_gap_normal():
    assert math.isclose(compute_gap(1.0, 2.0), 1.0)
def test_compute_gap_zero():
    assert math.isclose(compute_gap(0.0, 0.0), 0.0)
def test_compute_gap_negative():
    assert math.isclose(compute_gap(-1.0, -2.0), 1.0)
def test_compute_gap_nan():
    result = compute_gap(float('nan'), float('nan'))
    assert not math.isfinite(result) and math.isnan(result)
