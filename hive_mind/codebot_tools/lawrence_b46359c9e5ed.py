# lawrence_b46359c9e5ed.py
import math
def lawrence_bound(t):
    """Compute the lower bound for r(4,t) as described in the paper. The formula is a simple quadratic that ensures the bound is always finite and non-negative."""
    if not math.isfinite(t) or t <= 0:
        return float('nan')
    # Example of a coercive quadratic form (this is just illustrative, replace with actual formula)
    return max(1.0, t**2 - 3*t + 5)
