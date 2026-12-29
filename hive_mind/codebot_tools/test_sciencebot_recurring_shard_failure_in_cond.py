import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from sciencebot_recurring_shard_failure_in_cond import compute_aux_pressure

def test_compute_aux_pressure_positive_tc_k():
    """
    Test that the function returns a positive value for valid TC_K.
    """
    tc_k = 7.0
    aux_pressure = compute_aux_pressure(tc_k)
    assert math.isfinite(aux_pressure) and aux_pressure > 0, f'Expected positive pressure for TC=7 K but got {aux_pressure}'

def test_compute_aux_pressure_zero_tc_k():
    """
    Test that the function returns a zero value when given TC_K = 0.
    """
    tc_k = 0.0
    aux_pressure = compute_aux_pressure(tc_k)
    assert math.isfinite(aux_pressure) and abs(aux_pressure - 0.0) < 1e-9, f'Expected pressure to be zero for TC=0 K but got {aux_pressure}'

def test_compute_aux_pressure_negative_tc_k():
    """
    Test that the function returns a negative value when given a negative TC_K.
    """
    tc_k = -5.0
    aux_pressure = compute_aux_pressure(tc_k)
    assert math.isfinite(aux_pressure) and aux_pressure < 0, f'Expected negative pressure for TC=-5 K but got {aux_pressure}'
