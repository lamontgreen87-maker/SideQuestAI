import math
import numpy as np
from scipy.stats import ttest_ind

def compute_radius_valley_coupling(flux):
    """
    Compute radius valley coupling metric using flux values.
    Returns (coupling_value, is_valid)
    """
    if not isinstance(flux, (list, tuple)) or len(flux) < 2:
        raise ValueError("Input must be a non-empty list of numeric values.")

    try:
        flux = np.array(flux, dtype=float)
        mean_flux = float(np.mean(flux))
        std_dev = float(np.std(flux))
        coupling_value = (mean_flux - 0.5 * std_dev) / max(1e-9, abs(std_dev)) if abs(std_dev) > 1e-9 else np.nan
    except Exception:
        return None, False

    is_valid = not math.isnan(coupling_value)
    return coupling_value, is_valid
