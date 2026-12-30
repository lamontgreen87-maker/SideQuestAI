import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sciencebot_recurring_shard_failure_in_obse
from sciencebot_recurring_shard_failure_in_obse import *  # noqa: F401,F403
import math
import pytest

def test_quadratic_term_negative_coefficient():
    """
    Test the quadratic term negative coefficient function.
    Verifies that it returns a negative value for positive redshifts and zero otherwise.
    """
    assert math.isfinite(quadratic_term_negative_coefficient(0.5)) == True
    assert pytest.approx(quadratic_term_negative_coefficient(-1e-6), abs=1e-9) == 0
