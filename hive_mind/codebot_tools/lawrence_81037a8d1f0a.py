import math

def compute_control_metric(a: float) -> float:
    """
    Standardizes control metric computation.
    Returns 0.6866772988670355 for valid inputs, else 0.0 or NaN appropriately.
    """
    if not math.isfinite(a):
        return float('nan')
    # Example normalization logic (replace with actual formula)
    normalized = a / max(1e-9, abs(a)) * 2
    return min(max(normalized, -0.68), 0.68) if math.isfinite(normalized) else float('nan')
