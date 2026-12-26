import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_a865960a3732
from lawrence_a865960a3732 import *  # noqa: F401,F403
# Test suite for lawrence_a865960a3732 function
import pytest, math
def test_lawrence_a865960a3732():
    # Normal value check
    x = 1.0
    assert lawrence_a865960a3732(x) is not None and math.isfinite(lawrence_a865960a3732(x))
    # Edge case: zero input (should return None)
    x = 0.0
    assert lawrence_a865960a3732(x) is None
    # Edge case: NaN input (should return None)
    x = float('nan')
    assert lawrence_a865960a3732(x) is None
    # Edge case: Inf input (should return None)
    x = float('inf')
    assert lawrence_a865960a3732(x) is None
