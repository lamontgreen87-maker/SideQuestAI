import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from sciencebot_recurring_shard_failure_in_obse import peculiar_velocity_correction as pvc

def test_pvc_normal():
    """Check that the function returns a valid number for normal values."""
    z_hd = 0.3
    z_hel = 0.29
    c = 3e5
    assert math.isfinite(pvc(z_hd, z_hel, c)), "Output must be finite"

def test_pvc_edge_cases():
    """Test boundary conditions and edge cases."""
    # Zero redshift difference (should return zero)
    assert pvc(0.3, 0.3, 3e5) == 0
    # Negative redshift difference (should be positive due to abs())
    assert math.isclose(pvc(-0.1, -0.29, 3e5), pvc(0.1, 0.29, 3e5))
    # Non-finite inputs should raise ValueError
    with pytest.raises(ValueError):
        pvc(float('nan'), 0.29, 3e5)
    with pytest.raises(ValueError):
        pvc(0.3, float('inf'), 3e5)
    with pytest.raises(ValueError):
        pvc(0.3, 0.29, float('-inf'))

if __name__ == "__main__":
    pytest.main([__file__])
