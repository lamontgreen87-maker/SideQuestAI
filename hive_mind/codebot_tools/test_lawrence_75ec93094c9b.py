import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# test_lawrence_75ec93094c9b.py
import math
import pytest
from lawrence_75ec93094c9b import calculate_floor
def test_positive_precision():
    assert calculate_floor(1e-2) == 5e-3, "Floor must be positive"
def test_zero_precision_raises_error():
    with pytest.raises(ValueError):
        calculate_floor(0)
def test_negative_precision_raises_error():
    with pytest.raises(ValueError):
        calculate_floor(-1e-3)
def test_nan_precision_raises_error():
    with pytest.raises(ValueError):
        calculate_floor(math.nan)
def test_inf_precision_raises_error():
    with pytest.raises(ValueError):
        calculate_floor(math.inf)
