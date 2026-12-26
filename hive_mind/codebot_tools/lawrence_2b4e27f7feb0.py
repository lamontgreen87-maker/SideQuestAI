import math

def cubic_correction_factor(luminosity_distance_km, sec2_out=0.16):
    """Compute the cubic gravity correction factor for a given luminosity distance.

    Parameters
    ----------
    luminosity_distance_km : float
        Luminosity distance in km (must be positive).
    sec2_out : float, optional
        SEC2_OUT parameter from the paper (default: 0.16).

    Returns
    -------
    float
        Cubic gravity correction factor.
    """
    if not math.isfinite(luminosity_distance_km) or luminosity_distance_km <= 0:
        raise ValueError("Luminosity distance must be a positive finite number")
    return sec2_out * (luminosity_distance_km ** 3)

if __name__ == "__main__":
    # Example usage
    dist = 1e8  # km
    print(f"Cubic correction for {dist} km: {cubic_correction_factor(dist):.4f}")
