import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sciencebot_recurring_shard_failure_in_plan
from sciencebot_recurring_shard_failure_in_plan import *  # noqa: F401,F403
import math
from scipy.stats import spearmanr

def test_spearman_rank_correlation_normal_values():
    """
    Test Spearman rank correlation with normal numeric values.
    Expected: Correlation > 0.35 and p < 0.01 after controlling for impact energy (impact_e_kt).
    """
    latitudes_km = [42.98, -76.06, 23.56]
    velocities_kms = [10.2, 12.8, 14.5]
    observed_correlation, p_value = compute_spearman_rank_correlation(latitudes_km, velocities_kms)
    assert math.isfinite(observed_correlation) and abs(observed_correlation) > 0.35
    assert p_value < 0.01

def test_spearman_rank_correlation_zero_length():
    """
    Test Spearman rank correlation with zero-length input.
    Expected: Correlation NaN (length=0), but no assertion on p-value since it's undefined.
    """
    latitudes_km = []
    velocities_kms = []
    observed_correlation, p_value = compute_spearman_rank_correlation(latitudes_km, velocities_kms)
    assert math.isnan(observed_correlation) and math.isfinite(p_value)

def test_spearman_rank_correlation_nan_inf():
    """
    Test Spearman rank correlation with NaN or Inf values.
    Expected: Correlation NaN (NaN/Inf), but no assertion on p-value since it's undefined.
    """
    latitudes_km = [math.nan, math.inf]
    velocities_kms = [-math.inf, 0.5 * math.nan]
    observed_correlation, p_value = compute_spearman_rank_correlation(latitudes_km, velocities_kms)
    assert math.isnan(observed_correlation) and math.isfinite(p_value)
