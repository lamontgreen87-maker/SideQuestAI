import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from lawrence_ee811f96fcaf import lawrence_tension, math

@pytest.mark.parametrize('x,y', [
    (1.0, 2.0),
    (-3.0, -4.0),
    (math.pi / 4, math.pi / 3),
    (0.0, 0.0),
    (float('inf'), float('nan')),
])
def test_lawrence_tension(x, y):
    try:
        result = lawrence_tension(x, y)
        assert math.isfinite(result) or math.isnan(result), "Result must be finite or NaN"
    except ValueError as e:
        if not (math.isinf(x) or math.isnan(x) or math.isinf(y) or math.isnan(y)):
            raise AssertionError("Unexpected ValueError")
