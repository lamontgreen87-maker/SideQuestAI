import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from lawrence_b98c2d7de82e import lawrence_tension, math

@pytest.mark.parametrize('val', [0.5, -0.3, 1.0])
def test_normal(val):
    assert math.isclose(lawrence_tension(val), math.sqrt(1 - val**2))

def test_edge_cases():
    with pytest.raises(ValueError):
        lawrence_tension(float('nan'))
    with pytest.raises(ValueError):
        lawrence_tension(-1.5)

if __name__ == "__main__":
    pytest.main(['-v', __file__])
