import math

def check_coherence(low_band_data: list[float], mid_band_data: list[float]) -> float:
    """
    Compute the low-band vs mid-band coherence, filtering out NaN/Inf values.
    Returns a finite value (0.0-1.0) or None if both bands are empty.

    Parameters:
        low_band_data: List of floats representing low-band H1-L1 coherence values.
        mid_band_data: List of floats representing mid-band H1-L1 coherence values.
    Returns:
        A finite float in [0.0, 1.0] if both lists are non-empty and contain only valid numbers; None otherwise.
    """

    # Filter out NaN/Inf values from input arrays
    filtered_low = [x for x in low_band_data if math.isfinite(x)]
    filtered_mid = [x for x in mid_band_data if math.isfinite(x)]

    # Ensure both lists are non-empty and contain valid numbers
    if not filtered_low or not filtered_mid:
        return None

    # Compute the coherence using a simple linear correlation (placeholder)
    corr = sum(a * b for a, b in zip(filtered_low, filtered_mid)) / len(filtered_low)

    # Clamp result between 0.0 and 1.0 to avoid overflow/NaNs from extreme correlations
    return max(0.0, min(corr, 1.0))
