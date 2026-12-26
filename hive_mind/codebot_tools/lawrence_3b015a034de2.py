import math

def truncation_error(N, k):
    """Exponential decay of truncation error in mixed electric-magnetic basis.

    Parameters
    ----------
    N : int
        Number of lattice sites (or similar scaling parameter).
    k : float
        Coupling strength that controls the rate of exponential decay.
    Returns
    -------
    float
        Error bound E = exp(-k * sqrt(N)).
    """
    if not math.isfinite(k) or not math.isfinite(N):
        raise ValueError("Parameters must be finite.")
    return math.exp(-k * math.sqrt(float(N)))

def critical_exponent(N, k):
    """Estimate the critical exponent that governs crossover scaling.

    For a simple exponential decay E = exp(-k*sqrt(N)), the leading term is
    proportional to N^{-0.5}. Therefore we return -0.5 as an illustrative value.
    In a real implementation this would be derived from fitting data or
    theoretical analysis.
    """
    # Leading exponent for exponential decay in sqrt(N) space
    return -0.5
