import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest, math
from lawrence_87591eda5e3e import lawrence_tension

def test_normal_values():
    assert abs(lawrence_tension(2.0, 3.0) - 2.5) < 1e-6

def test_edge_cases():
    with pytest.raises(ValueError):
        lawrence_tension(float('nan'), 3.0)
    with pytest.raises(ValueError):
        lawrence_tension(2.0, float('-inf'))

def test_symmetry():
    assert math.isclose(lawrence_tension(4.0, 5.0), lawrence_tension(5.0, 4.0))
