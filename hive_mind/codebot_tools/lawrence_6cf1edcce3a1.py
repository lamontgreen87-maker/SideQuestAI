import math

def query_complexity(c, N):
    """Compute the expected number of queries for a quantum search over a finite field extension.

    Parameters
    ----------
    c : int
        Extension degree (must be >= 1).
    N : float
        Size of the domain (number of elements) - must be positive and finite.

    Returns
    -------
    float
        Estimated number of queries required for a successful search.
    """
    if not math.isfinite(N) or N <= 0:
        raise ValueError("Domain size N must be a positive, finite real number.")
    if c < 1:
        raise ValueError("Extension degree c must be at least 1.")

    # Simple model: for each extension we need sqrt(N) queries on average.
    return math.sqrt(N) * c
