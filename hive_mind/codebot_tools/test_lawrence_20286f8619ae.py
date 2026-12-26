import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# lawrence_20286f8619ae_test.py – Unit tests for the positivity kernel helper.

import math
import pytest
from lawrence_20286f8619ae import is_positive

def test_normal_values():
    assert is_positive(1.5) == True, "Positive number should be positive"
    assert is_positive(-2.3) == False, "Negative number should not be positive"
    assert is_positive(0.0) == False, "Zero should not be considered positive"


def test_edge_cases():
    # NaN and Inf are handled by math.isfinite which returns False for them.
    assert is_positive(float('nan')) == False, "NaN should not be positive"
    assert is_positive(float('inf')) == False, "Inf should not be positive"

if __name__ == '__main__':
    pytest.main(['-v', __file__])
