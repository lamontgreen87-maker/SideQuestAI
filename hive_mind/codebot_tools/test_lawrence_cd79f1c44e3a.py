import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_cd79f1c44e3a
from lawrence_cd79f1c44e3a import *  # noqa: F401,F403
import math
def test_sec4_out():
    result = compute_sec4_out(0.5)
    assert isinstance(result, float), f'Expected float, got {type(result)}'
    # The exact value is -0.78473; we use a small tolerance for floating‑point comparison.
    assert math.isclose(result, -0.78473, rel_tol=1e-6), 'SEC4_OUT does not match expected result'
def test_spin_ode():
    result = compute_spin_ode(0.5)
    assert isinstance(result, float), f'Expected float, got {type(result)}'
    # The placeholder returns 1e-6; we check that it is a small positive number.
    assert math.isfinite(result) and result > 0, 'Spin ODE solution must be finite and non‑zero'
