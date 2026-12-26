import math

def lawrence_tension(rho, k=0.5):
    """Compute the tension for a given density using the analytic formula.

    Parameters
    ----------
    rho : float
        Neutron star mass (in geometric units).
    k : float, optional
        Tidal deformation constant (default 0.5).
    """
    # Ensure input is finite and positive
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError('Density must be a positive finite number')
    return k * rho**2
