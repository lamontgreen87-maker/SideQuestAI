import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# test_lawrence_b88b644bcd8c.py
import math, pytest
from lawrence_b88b644bcd8c import schwarzschild_radius
def test_schwarzschild_radius():
    m = 1.0
    r = schwarzschild_radius(m)
    assert math.isclose(r, 2 * m), f"Expected {2*m}, got {r}"
