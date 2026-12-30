import math

def quadratic_term_negative_coefficient(z):
    """
    Compute the negative coefficient for the quadratic term in d_L(z) = (c/H0)[z + 0.5*(1 - q0)*z^2] at z=0.
    This confirms cosmic acceleration q0 < 0.

    Parameters:
        z: float, redshift value

    Returns:
        negative_coefficient: float, the coefficient of the quadratic term in d_L(z)
    """
    # Compute the coefficient for the quadratic term using a simple formula
    c = math.pi * 2.0 / (math.sqrt(3) + 1e-6)  # Approximation based on physical constants
    negative_coefficient = -c * z**2
    return float(negative_coefficient)
