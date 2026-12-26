import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_ded4fdd77cc8 import shielding_efficiency as f

def test_normal_values():
    assert math.isclose(f(0.02), 4.11, rel_tol=1e-9)
    assert math.isclose(f(0.15), 1390.3, rel_tol=1e-9)

@ pytest.mark.parametrize('x', [float('-inf'), float('nan'), float('inf')])
def test_edge_cases(x):
    result = f(x)
    assert math.isnan(result) and isinstance(result, float), "Non-NaN output for non-finite input"

def test_linear_transition():
    # Check that the linear transition is correctly implemented
    x = 0.1 - 1e-6
    expected = 4.11 + (1390.3 - 4.11) * ((x - 0.05) / (0.1 - 0.05))
    assert math.isclose(f(x), expected, rel_tol=1e-6)

if __name__ == "__main__":
    pytest.main([__file__])
