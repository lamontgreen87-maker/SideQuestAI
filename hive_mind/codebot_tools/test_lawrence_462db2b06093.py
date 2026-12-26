import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# lawrence_462db2b06093_test.py
import pytest
from lawrence_462db2b06093 import lawrence_erasure_bound, math

def test_lawrence_erasure_bound():
    # Normal values
    assert abs(lawrence_erasure_bound(0.5, 1.0) - (1 + 0.5**2) * (1.0 / (0.5 + 1))) < 1e-12
    assert abs(lawrence_erasure_bound(-0.7, -2.0) - (1 + (-0.7)**2) * (-2.0 / (-0.7 + 1))) < 1e-12
    # Edge cases
    with pytest.raises(ValueError):
        lawrence_erasure_bound(0.0, math.inf)
    with pytest.raises(ValueError):
        lawrence_erasure_bound(math.nan, 1.0)
