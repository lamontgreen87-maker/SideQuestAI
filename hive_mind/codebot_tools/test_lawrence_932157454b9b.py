import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_932157454b9b import lawrence_tension_helper

def test_positive_r():
    result = lawrence_tension_helper(1.0, 1e6, 1e6)
    assert isinstance(result, float) and math.isfinite(result), 'Result must be a finite number'

def test_non_negative_masses():
    with pytest.raises(ValueError):
        lawrence_tension_helper(1.0, -1e-3, 1e6)

    with pytest.raises(ValueError):
        lawrence_tension_helper(1.0, 1e6, math.nan)

def test_zero_masses():
    result = lawrence_tension_helper(1.0, 0, 0)
    assert isinstance(result, float) and not math.isinf(result), 'Zero masses should return a finite number'

if __name__ == "__main__":
    pytest.main([__file__])
