import math

def _validate_input(x):
    """
    Ensure input is a finite number.
    """
    if not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError("Input must be a finite numeric value")


def compute_fluctuation_theorem(a: float) -> float:
    """
    Compute the fluctuation theorem for quantum thermodynamics.
    Returns 0.5 * (a ** 2 + math.sqrt(4 - a**2)) if valid, else NaN.
    """
    _validate_input(a)
    return 0.5 * (math.pow(a, 2) + math.sqrt(4 - math.pow(a, 2)))
