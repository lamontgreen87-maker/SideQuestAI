import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# test_lawrence_64457ff41916.py
import math
import pytest
from lawrence_64457ff41916 import compute_entropy

def test_compute_entropy_positive():
    """Check that the entropy function returns a positive, finite value for valid β."""
    beta = 2.0
    ent = compute_entropy(beta)
    assert math.isfinite(ent) and ent > 0, f"Entropy {ent} is not positive or finite for β={beta}"

def test_compute_entropy_zero_beta_raises():
    """Ensure the function raises a ValueError when β is non-positive."""
    with pytest.raises(ValueError):
        compute_entropy(0.0)

    with pytest.raises(ValueError):
        compute_entropy(-1.0)

def test_compute_entropy_nan_inf_raises():
    """Check that NaN and Inf inputs raise a ValueError."""
    for val in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            compute_entropy(val)

if __name__ == "__main__":
    pytest.main([__file__])
