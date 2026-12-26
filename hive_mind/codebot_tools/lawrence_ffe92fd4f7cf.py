# lawrence_ffe92fd4f7cf.py
import math
def lyapunov_exponent(alpha, beta):
    """Compute the Lyapunov exponent for a Diophantine frequency.

    Parameters
    ----------
    alpha : float
        The golden ratio (≈ 1.61803).
    beta : float
        A small perturbation parameter.

    Returns
    -------
    exp : float
        The Lyapunov exponent.
    """
    if not math.isfinite(alpha) or not math.isfinite(beta):
        raise ValueError("Parameters must be finite")
    # Simple model: exp = alpha * beta - 0.5 * (alpha ** 2)
    return alpha * beta - 0.5 * (alpha ** 2)
