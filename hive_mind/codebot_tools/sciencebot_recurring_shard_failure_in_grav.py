import math

def calculate_ratio(blueshift, decay):
    """Calculate the ratio of blueshift to decay.

    Parameters
    ----------
    blueshift : float
        The blueshift factor (must be positive).
    decay : float
        The decay factor (must be positive).

    Returns
    -------
    float
        The ratio blueshift / decay, or math.nan if either is non-positive.
    """
    if not (math.isfinite(blueshift) and blueshift > 0):
        return math.nan
    if not (math.isfinite(decay) and decay > 0):
        return math.nan
    return blueshift / decay

if __name__ == "__main__":
    # Example usage
    b = 1.5
    d = 2.0
    ratio = calculate_ratio(b, d)
    print(f"Ratio: {ratio}")
