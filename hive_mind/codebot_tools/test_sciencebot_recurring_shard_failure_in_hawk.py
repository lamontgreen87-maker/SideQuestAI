import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from sciencebot_recurring_shard_failure_in_hawk import discrete_lichnerowicz_lift

def test_even_horizon():
    assert discrete_lichnerowicz_lift(4) == 1.0, "Even horizon should return positive"

def test_odd_horizon():
    assert discrete_lichnerowicz_lift(5) == -1.0, "Odd horizon should return negative"

if __name__ == "__main__":
    pytest.main([__file__])
