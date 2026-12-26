import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_ee6a1efbebb3 import lawrence_ee6a1efbebb3
def test_lawrence_tension_id_check():
    with pytest.raises(ValueError):
        lawrence_ee6a1efbebb3('wrong_id', 'Medical Imaging / Cardiology')
    with pytest.raises(ValueError):
        lawrence_ee6a1efbebb3('adv_f699d1087025', 'Wrong Domain')
def test_domain_check():
    with pytest.raises(ValueError):
        lawrence_ee6a1efbebb3('adv_f699d1087025', '')
    with pytest.raises(ValueError):
        lawrence_ee6a1efbebb3('adv_f699d1087025', None)
def test_valid_input():
    result = lawrence_ee6a1efbebb3('adv_f699d1087025', 'Medical Imaging / Cardiology')
    assert math.isfinite(result), f'Result {result} is not a finite number'
