import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
import lawrence_3b015a034de2
from lawrence_3b015a034de2 import *  # noqa: F401,F403
def test_truncation_error():
    N = 1e6
    k = 0.1
    err = truncation_error(int(N), float(k))
    assert math.isfinite(err)
    # Simple sanity check: error should be very small for large N and moderate k.
    assert err < 1e-3, f"Error {err} not sufficiently suppressed"

def test_critical_exponent():
    exp = critical_exponent(10**6, 0.2)
    assert math.isfinite(exp), "Critical exponent must be finite"
    # Expected leading term is -0.5 for the chosen scaling.
    assert abs(exp + 0.5) < 1e-3

def test_edge_cases():
    with pytest.raises(ValueError):
        truncation_error(-1, 0.2)
    with pytest.raises(ValueError):
        truncation_error(10**6, math.inf)
