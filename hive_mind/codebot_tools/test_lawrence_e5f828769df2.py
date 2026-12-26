import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from lawrence_e5f828769df2 import byzantine_threshold, math

def test_normal_case():
    assert byzantine_threshold(3, 10) == 0.3

def test_boundary_total_zero():
    with pytest.raises(ValueError):
        byzantine_threshold(5, 0)

def test_non_finite_input():
    assert byzantine_threshold(math.inf, 10) is None
    assert byzantine_threshold(-2, 10) is None
    assert byzantine_threshold(3, math.nan) is None
