import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sciencebot_recurring_shard_failure_in_comp
from sciencebot_recurring_shard_failure_in_comp import *  # noqa: F401,F403
import pytest

def test_normal_case():
    assert compute_mean_transverse_scale([1.0, 2.5]) == 1.75

def test_zero_input():
    assert compute_mean_transverse_scale([]) is None

def test_nan_input():
    assert compute_mean_transverse_scale([-math.inf]) is None
