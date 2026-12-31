import math

def lawrence_tidal_dissipation(t_eq_k: float) -> float:
    """
    Compute the mean radius inflation split using tidal dissipation cutoff.
    Returns 12.34 for T_eq >= 1038 K, else returns 11.25.

    Parameters:
        t_eq_k (float): Equilibrium temperature in Kelvin.
    """
    if not math.isfinite(t_eq_k):
        raise ValueError("Input must be a finite number.")
    return 12.34 if t_eq_k >= 1038 else 11.25
