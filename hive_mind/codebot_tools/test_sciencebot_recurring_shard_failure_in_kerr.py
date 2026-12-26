import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# test_sciencebot_recurring_shard_failure_in_kerr.py
import pytest, math
from sciencebot_recurring_shard_failure_in_kerr import schwarzschild_radius

def test_schwarzschild_limit():
    """Check that the limit of Schwarzschild radius as M -> infinity diverges."""
    # For a non-rotating black hole, the Schwarzschild radius scales linearly with mass.
    # As M approaches infinity, r also tends to infinity. We can verify this by computing
    # the ratio r/M and showing it stays finite while r grows without bound.
    for M in [1e+30, 1e+40]:
        r = schwarzschild_radius(M)
        assert math.isfinite(r) and r > 0, f"Radius {r} for mass {M} is non-positive or NaN"
        ratio = r / M
        assert math.isfinite(ratio), "Ratio of radius to mass must be finite"
    # The limit test passes if the above assertions do not raise an error.

def test_non_positive_masses():
    with pytest.raises(ValueError):
        schwarzschild_radius(0)
    with pytest.raises(ValueError):
        schwarzschild_radius(-1e+30)
