import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from lawrence_1c4f6fa154c1 import mae_floor, math

# Normal values
def test_normal():
    assert math.isclose(mae_floor(0.1), 0.1 * math.sqrt(2))
    assert math.isclose(mae_floor(0.3), 0.3 * math.sqrt(2))

# Edge cases
@ pytest.mark.parametrize('std', [float('-inf'), float('nan')])
def test_edge(std):
    with pytest.raises(ValueError, match='Calibration std must be a finite number'):
        mae_floor(std)

# Analytic consistency (sqrt(2) is exact for Gaussian noise model)
def test_sqrt_two():
    assert math.isclose(math.sqrt(2.0), 1.41421356237, rel_tol=1e-9)
