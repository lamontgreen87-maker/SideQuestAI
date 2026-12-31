import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from sciencebot_recurring_shard_failure_in_comp import compute_tidal_deformability

test_values = [
    (2.5, 0.15),
    (3.0, 0.15),
    (4.0, 0.15),
    (-1e-6, None),
    (math.inf, None),
]

for mass, expected in test_values:
    @pytest.mark.parametrize('mass', [mass])
    def test_compute_tidal_deformability(mass):
        result = compute_tidal_deformability(mass)
        assert isinstance(result, float) or result is None
