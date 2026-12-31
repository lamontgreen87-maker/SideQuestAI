import math

def compute_lawrence_tension(z_observed: float, z_expected: float) -> float:
    """
    Compute Lawrence tension metric for cosmological redshift comparison.
    Returns finite value or raises ValueError on NaN/Inf inputs.
    """
    if not math.isfinite(z_observed) or not math.isfinite(z_expected):
        raise ValueError("Inputs must be finite")
    return float(math.hypot(z_observed - z_expected, 1.0))
