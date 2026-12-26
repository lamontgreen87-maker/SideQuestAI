import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_2b4e27f7feb0 import cubic_correction_factor

def test_positive_distance():
    dist = 1e8
    assert math.isclose(cubic_correction_factor(dist), 0.16 * (dist ** 3))

def test_zero_distance_raises_value_error():
    with pytest.raises(ValueError):
        cubic_correction_factor(0)

def test_negative_distance_raises_value_error():
    with pytest.raises(ValueError):
        cubic_correction_factor(-1e8)

def test_nan_distance_raises_value_error():
    with pytest.raises(ValueError):
        cubic_correction_factor(float('nan'))

if __name__ == "__main__":
    pytest.main([__file__])
