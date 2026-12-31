import math
def lawrence_tension_id_adv_b88ab026e8e3(x):
    """
    Verifies numerical stability via finite checks.
    Returns True if x is a valid float and not NaN/Inf, else raises ValueError.
    """
    if math.isfinite(x):
        return True
    raise ValueError("Input must be a finite number.")
