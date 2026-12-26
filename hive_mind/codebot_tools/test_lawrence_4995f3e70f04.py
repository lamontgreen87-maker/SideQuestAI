import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_4995f3e70f04
from lawrence_4995f3e70f04 import *  # noqa: F401,F403
import math

def test_impulse_saturation_impulse():
    m = 5.97e24
    r = 6371e3
    result = impulse_saturation_impulse(m, r)
    assert math.isfinite(result), f"Impulse not finite: {result}"

def test_impulse_saturation_impulse_analytic():
    m = 5.97e24
    r = 6371e3
    imp_std = impulse_saturation_impulse(m, r)
    imp_analytic = impulse_saturation_impulse_analytic(m, r)
    assert math.isfinite(imp_analytic), f"Analytic impulse not finite: {imp_analytic}"
    tol = 1e-6 * imp_std
    assert abs(imp_std - imp_analytic) <= tol, "Impulse mismatch exceeds tolerance"
