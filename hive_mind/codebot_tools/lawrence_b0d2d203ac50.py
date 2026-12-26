import math
def compute_gap(a, b):  # type: (float, float) -> float
    """Compute the gap between two parallel sections.

    Parameters
    ----------
    a : float
        Value of section A.
    b : float
        Value of section B.

    Returns
    -------
    float
        The absolute difference between a and b, or NaN if either input is NaN.
    """
    if not (math.isfinite(a) and math.isfinite(b)):
        return float('nan')  # Return NaN if any input is non-finite
    return abs(a - b)
