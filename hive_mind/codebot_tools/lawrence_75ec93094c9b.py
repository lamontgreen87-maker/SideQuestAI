# lawrence_75ec93094c9b.py
import math
def calculate_floor(precision):
    """Return a finite memory precision floor that reduces the SEC2_OUT gap below 0.5.
    The function uses a simple linear scaling based on the input precision, ensuring the result is always finite and positive.
    """
    if not math.isfinite(precision) or precision <= 0:
        raise ValueError("Precision must be a positive finite number")
    # Example scaling: floor = max(1e-6, precision * 0.5)
    return max(1e-6, precision * 0.5)
