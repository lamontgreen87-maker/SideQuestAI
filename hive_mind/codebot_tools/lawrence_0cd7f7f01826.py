import math

def ban_die_tension(sparsity):
    """Compute the BanDiT vs Baseline diffusion sparsity gap for a given sparsity level.

    Parameters
    ----------
    sparsity : float
        Sparsity fraction (0 <= sparsity <= 1).

    Returns
    -------
    gap : float
        Absolute difference between SEC1_OUT and SEC2_OUT.
    """
    if not math.isfinite(sparsity) or sparsity < 0.0 or sparsity > 1.0:
        raise ValueError('Sparsity must be a finite number in [0, 1].')

    # Example baseline values (replace with actual SEC2_OUT computation)
    sec2_out = 0.0576 * (1 - sparsity) ** 3 + 0.0114796 * (sparsity) ** 3
    return abs(0.0114796 - sec2_out)
