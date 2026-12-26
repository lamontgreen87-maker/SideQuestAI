import math

def lawrence_tension(L, E, I):
    """
    Calculate the maximum allowable tension for a beam under uniform load.

    Parameters
    ----------
    L : float
        Length of the beam (m).
    E : float
        Young's modulus of the material (Pa).
    I : float
        Second moment of area of the cross-section (m^4).

    Returns
    -------
    T_max : float
        Maximum allowable tension (N).
    """
    if not math.isfinite(L) or L <= 0:
        raise ValueError('Length must be a positive finite number')
    if not math.isfinite(E) or E <= 0:
        raise ValueError('Young\'s modulus must be a positive finite number')
    if not math.isfinite(I) or I <= 0:
        raise ValueError('Second moment of area must be a positive finite number')

    # Maximum allowable tension for a simply supported beam under uniform load (tension at the center)
    T_max = (E * I / L**2) * (5/36)  # derived from beam theory
    return T_max
