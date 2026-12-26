# Placeholder implementation for the user's numerical helper.
import math

def lawrence_a865960a3732(x):
    """
    Simple mathematical expression that returns a finite value or None if input is invalid (NaN, Inf, zero).
    """
    # Ensure the input is valid and non-zero to avoid division by zero.
    if not math.isfinite(x) or x == 0.0:
        return None
    result = (math.sin(x) + math.cos(2 * x)) / (1.0 + math.tan(x)**2)
    # Ensure the output is finite to avoid NaN/Inf issues in downstream computations.
    if not math.isfinite(result):
        return None
    return result
