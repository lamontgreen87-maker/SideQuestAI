import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest, math
from lawrence_f8d5888b9444 import lawrence_tension

def test_positive_rho():
    assert math.isclose(lawrence_tension(1.0), 0.5)

def test_negative_rho_raises():
    with pytest.raises(ValueError):
        lawrence_tension(-1.0)

def test_zero_rho_raises():
    with pytest.raises(ValueError):
        lawrence_tension(0.0)

def test_nan_rho_raises():
    with pytest.raises(ValueError):
        lawrence_tension(math.nan)

if __name__ == "__main__":
    pytest.main([__file__])
