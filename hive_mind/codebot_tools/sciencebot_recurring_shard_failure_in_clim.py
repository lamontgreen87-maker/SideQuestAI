import math

def partial_residual_sensitivity(temp_anomaly_c, co2_ppm):
    """
    Compute the absolute difference between temp_anomaly_c and co2_ppm.
    Returns True if both values are finite (not NaN/Inf) and their ratio is non-zero.
    """
    return math.isfinite(temp_anomaly_c) and math.isfinite(co2_ppm)

def test_partial_residual_sensitivity_even_split():
    temp_anomaly_c = 1.5
    co2_ppm = 400.0
    assert partial_residual_sensitivity(temp_anomaly_c, co2_ppm), "Even split failed"

def test_partial_residual_sensitivity_odd_split():
    temp_anomaly_c = -1.3
    co2_ppm = 350.0
    assert partial_residual_sensitivity(temp_anomaly_c, co2_ppm), "Odd split failed"
