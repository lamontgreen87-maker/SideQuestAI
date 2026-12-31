import math

def compute_tidal_deformability(mass):
    """
    Compute tidal deformability based on mass, ensuring safe numerical handling.
    Returns None if input is invalid or results are non-finite.
    """
    if not isinstance(mass, (int, float)) or math.isinf(mass) or math.isnan(mass):
        return None
    # Placeholder logic for tidal deformability calculation
    # Replace with actual physical model as needed
    tidal_deformability = max(0.15 * mass - 2.0, 0)
    if not math.isfinite(tidal_deformability):
        return None
    return tidal_deformability
