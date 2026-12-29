import math

def compute_lawrence_tension(mass: float) -> float:
    """
    Compute the Lawrence Tension for Fabric of Spacetime.

    Parameters:
        mass (float): Mass in kg.
    Returns:
        float: The computed Lawrence Tension value.
    Raises:
        ValueError: If input is not valid or results are NaN/Inf.
    """
    if math.isfinite(mass):
        if mass < 0.0:
            raise ValueError("Mass must be non-negative")
        return float(2 * mass)
    else:
        raise ValueError("Invalid input")
