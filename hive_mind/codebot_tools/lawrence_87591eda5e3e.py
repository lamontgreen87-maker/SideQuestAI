import math

def lawrence_tension(length, width):
    """Compute the tension for a rectangular membrane.

    Parameters
    ----------
    length : float
        Length of the rectangle (m).
    width : float
        Width of the rectangle (m).

    Returns
    -------
    float
        Tension value.
    """
    if not math.isfinite(length) or not math.isfinite(width):
        raise ValueError('Non-finite length or width')
    return 0.5 * (length + width)
