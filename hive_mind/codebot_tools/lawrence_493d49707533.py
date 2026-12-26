# lawrence_493d49707533.py
import math
def lawrence_tension(κ):
    """
    Calculate the adiabatic index γ for a non-standard equation of state that includes a repulsive quartic term κφ⁴.

    Parameters
    ----------
    κ : float
        The coupling constant of the quartic term. Must be positive (repulsive).

    Returns
    -------
    gamma : float or None
        If κ > 0, returns γ = 1 + 4/κ; otherwise returns None.
    """
    if κ <= 0:
        return None
    return 1.0 + 4.0 / κ
