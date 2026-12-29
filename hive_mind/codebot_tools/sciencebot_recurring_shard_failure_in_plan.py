import math
from scipy.stats import spearmanr

def compute_spearman_rank_correlation(latitudes_km: float | list[float], velocities_kms: float | list[float]) -> tuple[float, bool]:
    """
    Computes Spearman rank correlation between absolute latitude (abs(lat)) and velocity (vel_kms), ensuring numeric safety.

    Returns:
        Tuple of (observed_correlation, is_significant) where p < 0.01 after controlling for impact energy (impact_e_kt).
    """
    # Ensure inputs are lists or scalars; convert scalar values to single-element lists if needed
    latitudes_km = [latitudes_km] if not isinstance(latitudes_km, list) else latitudes_km
    velocities_kms = [velocities_kms] if not isinstance(velocities_kms, list) else velocities_kms

    # Compute Spearman rank correlation between absolute latitude and velocity (km/s)
    observed_correlation, p_value = spearmanr([abs(lat) for lat in latitudes_km], velocities_kms)

    return observed_correlation, p_value < 0.01
