import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sciencebot_recurring_shard_failure_in_seis
from sciencebot_recurring_shard_failure_in_seis import *  # noqa: F401,F403
import math

def test_compute_energy_ratio() -> None:
    # Test a range of magnitudes to ensure the ratio is within expected bounds
    for mag in [2.0, 3.5, 6.0]:
        ratio = compute_energy_ratio(mag)
        assert math.isfinite(ratio), f"Ratio {ratio} not finite for magnitude={mag}"
        # Expected range: ~1.0 to ~2.4 (for mag=6) with a small tolerance
        lower_bound = 1.0 + 0.15 * mag - 0.01
        upper_bound = 1.0 + 0.15 * mag + 0.01
        assert lower_bound <= ratio <= upper_bound, f"Ratio {ratio} out of expected bounds for magnitude={mag}"
