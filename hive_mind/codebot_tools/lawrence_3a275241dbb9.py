import math

def lawrence_tension(rho, v, B):
    """
    Compute the Lorentz–Magnetic Tension for a relativistic jet.

    Parameters
    ----------
    rho : float
        Proper density (kg m^-3).
    v : float
        Proper velocity (m s^-1) – must be < c.
    B : float
        Magnetic field strength (T).

    Returns
    -------
    T : float
        Lorentz–Magnetic tension (Pa).
    """
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("Density must be a positive finite number.")
    if not math.isfinite(v) or v < 0 or v >= math.sqrt(1 - 1e-6):
        raise ValueError("Velocity must be non-negative and less than the speed of light (c).")
    if not math.isfinite(B) or B <= 0:
        raise ValueError("Magnetic field strength must be a positive finite number.")

    gamma = 1 / math.sqrt(1 - v**2)
    T = rho * gamma * v**2 + (B**2) / (8 * math.pi * rho)
    return T
