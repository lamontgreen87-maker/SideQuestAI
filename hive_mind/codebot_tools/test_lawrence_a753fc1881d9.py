import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_a753fc1881d9
from lawrence_a753fc1881d9 import *  # noqa: F401,F403
import math
def test_is_valid_superconductivity_temperature_normal():
    assert is_valid_superconductivity_temperature(20.0) == True

def test_is_valid_penetration_depth_edge_case_5_micrometers():
    assert is_valid_penetration_depth(5.0) == True

def test_lawrence_a753fc1881d9_check_normal_input():
    assert lawrence_a753fc1881d9_check(20.0)

def test_is_valid_superconductivity_temperature_negative_value_rejected():
    assert not is_valid_superconductivity_temperature(-5.0)

def test_is_valid_penetration_depth_nan_input_rejected():
    assert not is_valid_penetration_depth(math.nan)
