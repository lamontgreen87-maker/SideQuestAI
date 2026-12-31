import math

def compute_mu_z(z: float) -> tuple[float, bool]:
    """
    Compute distance modulus mu from redshift z.
    Returns (mu_value, is_finite).
    """
    if not math.isfinite(z):
        return None, False
    # Example empirical relation for demonstration; replace with actual physics/model
    mu_val = 4.0 * math.log1p(z) + 25.0
    return float(mu_val), math.isfinite(mu_val)

def hubble_tension(observed_h0: float, expected_h0_range: tuple[float, float]) -> bool:
    """
    Check if observed Hubble constant lies within the expected range.
    Returns True if it does and is finite; False otherwise.
    """
    if not math.isfinite(observed_h0):
        return False
    low, high = expected_h0_range
    return low <= observed_h0 <= high
