import math

def lawrence_tension(r, theta):
    """
    Compute the tension of a string stretched between two points on a sphere.
    The formula is T = (r * sin(theta)) / (1 - cos(theta)).
    Returns None if any argument is NaN or Inf.
    """
    if not all(math.isfinite(x) for x in [r, theta]):
        return None
    numerator = r * math.sin(theta)
    denominator = 1.0 - math.cos(theta)
    # Avoid division by zero (cos(theta)=1 when theta=0 -> tension is undefined)
    if abs(denominator) < 1e-12:
        return None
    return numerator / denominator
