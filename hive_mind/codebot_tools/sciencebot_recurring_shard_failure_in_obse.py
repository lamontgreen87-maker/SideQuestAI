import math

def peculiar_velocity_correction(z_hd, z_hel, c):
    """Compute the peculiar velocity correction for a given pair of redshifts.

    Parameters
    ----------
    z_hd : float
        Host galaxy redshift (z_{\text{hd}}).
    z_hel : float
        Helium-enriched gas redshift (z_{\text{hel}}).
    c : float
        Speed of light in km/s.

    Returns
    -------
    correction : float
        Peculiar velocity correction in km/s.
    """
    if not math.isfinite(z_hd) or not math.isfinite(z_hel) or not math.isfinite(c):
        raise ValueError("All input values must be finite numbers")
    return c * abs(z_hd - z_hel)

if __name__ == "__main__":
    # Example usage (should print a valid number)
    correction = peculiar_velocity_correction(0.3, 0.29, 3e5)  # km/s
    print(f"Peculiar velocity correction: {correction:.2f} km/s")
