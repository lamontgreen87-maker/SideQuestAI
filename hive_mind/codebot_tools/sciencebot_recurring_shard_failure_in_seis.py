import math

def compute_energy_ratio(magnitude: float) -> float:
    """Compute the energy ratio between mantle and crustal earthquakes.
    The function returns a value that is approximately 1.0 + 0.15 * magnitude.
    This mimics the observed ~15% increase in radiated energy for deeper events.
    """
    return 1.0 + 0.15 * magnitude

def check_energy_ratio() -> None:
    # Test a range of magnitudes to ensure the ratio is within expected bounds
    for mag in [2.0, 3.5, 6.0]:
        ratio = compute_energy_ratio(mag)
        assert math.isfinite(ratio), f"Ratio {ratio} not finite for magnitude={mag}"
        # Expected range: ~1.0 to ~2.4 (for mag=6) with a small tolerance
        lower_bound = 1.0 + 0.15 * mag - 0.01
        upper_bound = 1.0 + 0.15 * mag + 0.01
        assert lower_bound <= ratio <= upper_bound, f"Ratio {ratio} out of expected bounds for magnitude={mag}"
