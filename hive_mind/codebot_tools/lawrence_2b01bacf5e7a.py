import math

def calculate_seismic_velocity(gamma: float, density: float) -> float:
    """
    Compute seismic wave velocity using the formula v = sqrt(G/ρ), where G is shear modulus and ρ is density.
    Raises ValueError for non-finite or negative inputs.
    """
    if not math.isfinite(gamma) or not math.isfinite(density):
        raise ValueError("Inputs must be finite")
    if gamma <= 0.0 or density <= 0.0:
        raise ValueError("Gamma and density must be positive")
    return math.sqrt(gamma / density)

# Optional: Add additional domain-specific utility functions here
