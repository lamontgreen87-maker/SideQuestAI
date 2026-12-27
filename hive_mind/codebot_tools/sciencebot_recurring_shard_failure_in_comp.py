import math

def compute_mean_transverse_scale(globular_clusters):
    """
    Compute mean transverse scale via secondary spectrum analysis.
    Returns None if input is invalid or NaN/Inf detected.
    """
    # Validate inputs (e.g., non-empty list of positive floats)
    if not isinstance(globular_clusters, list) or len(globular_clusters) == 0:
        return None
    for val in globular_clusters:
        if not math.isfinite(val):
            return None
    # Perform secondary spectrum analysis (placeholder logic)
    mean_transverse_scale = sum(globular_clusters) / len(globular_clusters)
    return float(mean_transverse_scale)
