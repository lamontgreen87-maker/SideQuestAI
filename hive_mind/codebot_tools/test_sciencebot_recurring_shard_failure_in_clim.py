import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sciencebot_recurring_shard_failure_in_clim
from sciencebot_recurring_shard_failure_in_clim import *  # noqa: F401,F403
import math

def test_partial_residual_sensitivity_even_split():
    temp_anomaly_c = 1.5
    co2_ppm = 400.0
    assert partial_residual_sensitivity(temp_anomaly_c, co2_ppm), "Even split failed"

def test_partial_residual_sensitivity_odd_split():
    temp_anomaly_c = -1.3
    co2_ppm = 350.0
    assert partial_residual_sensitivity(temp_anomaly_c, co2_ppm), "Odd split failed"
