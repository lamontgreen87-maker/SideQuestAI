import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from sciencebot_recurring_shard_failure_in_grav import check_coherence

def test_check_coherence_normal_values():
    low_band_data = [0.85, 0.92, 0.76]
    mid_band_data = [1.03, 0.94, 0.89]
    expected_output = max(0.0, min(sum(a * b for a, b in zip(low_band_data, mid_band_data)) / len(low_band_data), 1.0))
    assert check_coherence(low_band_data, mid_band_data) == pytest.approx(expected_output)


def test_check_coherence_edge_case_zero_arrays():
    low_band_data = []
    mid_band_data = [1.23]
    expected_output = None
    assert check_coherence(low_band_data, mid_band_data) is None


def test_check_coherence_edge_case_one_valid_value_per_array():
    low_band_data = [0.85]
    mid_band_data = [1.23]
    expected_output = max(0.0, min(sum(a * b for a, b in zip(low_band_data, mid_band_data)) / len(low_band_data), 1.0))
    assert check_coherence(low_band_data, mid_band_data) == pytest.approx(expected_output)


def test_check_coherence_edge_case_one_valid_value_per_array_with_nan():
    low_band_data = [math.nan]
    mid_band_data = [1.23]
    expected_output = None
    assert check_coherence(low_band_data, mid_band_data) is None
