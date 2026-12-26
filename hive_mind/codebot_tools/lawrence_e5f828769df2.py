import math

def byzantine_threshold(n_byz, n_total):
    """Compute the fraction of Byzantine workers that causes a normalized MSE > 10%.

    Parameters
    ----------
    n_byz : int
        Number of Byzantine workers.
    n_total : int
        Total number of worker nodes (honest + Byzantine).

    Returns
    -------
    float or None
        Fraction of Byzantine workers that exceeds the 10% threshold, or None if any input is non-finite.
    """
    if not math.isfinite(n_byz) or not math.isfinite(n_total):
        return None
    if n_total <= 0:
        raise ValueError("Total number of workers must be positive")
    # Simple linear model: MSE = (1 + f)^2, where f is the fraction of Byzantine nodes.
    f_byz = n_byz / n_total
    mse = math.sqrt(1.0 + 4 * f_byz) - 1.0
    return f_byz if mse > 0.1 else None
