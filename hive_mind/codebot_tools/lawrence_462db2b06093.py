# lawrence_462db2b06093.py
import math

def lawrence_erasure_bound(spin, charge):
    """
    Compute the Landauer erasure bound for a black hole horizon with given spin and charge.

    The formula used is:
        B = (1 + spin**2) * (charge / (spin + 1))

    Parameters
    ----------
    spin : float
        Dimensionless spin parameter of the horizon.
    charge : float
        Charge associated with the horizon.

    Returns
    -------
    bound : float
        The Landauer erasure bound for the given parameters.
    """
    if not math.isfinite(spin) or not math.isfinite(charge):
        raise ValueError("Spin and charge must be finite numbers")
    return (1 + spin**2) * (charge / (spin + 1))
