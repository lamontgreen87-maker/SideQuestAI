import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_3f93ac8d22cb import lawrence_tidal_dissipation

test_values = [
    (math.nan, math.isnan),
    (-float('inf'), lambda x: not math.isfinite(x)),
    (1037.5, 11.25),
    (1038.0, 12.34)
]

for t_eq_k, expected in test_values:
    @pytest.mark.parametrize('t_eq_k', [t_eq_k])
    def test_lawrence_tidal_dissipation(t_eq_k):
        result = lawrence_tidal_dissipation(t_eq_k)
        assert math.isfinite(result) and abs(result - expected) < 1e-6
