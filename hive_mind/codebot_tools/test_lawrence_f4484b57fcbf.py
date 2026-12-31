import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_f4484b57fcbf
from lawrence_f4484b57fcbf import *  # noqa: F401,F403
import math
import pytest
def test_lawrence_tension_id_adv_b88ab026e8e3_normal():
    assert lawrence_tension_id_adv_b88ab026e8e3(4.5) is True

def test_lawrence_tension_id_adv_b88ab026e8e3_zero_edge_case():
    assert lawrence_tension_id_adv_b88ab026e8e3(0.0) is True

def test_lawrence_tension_id_adv_b88ab026e8e3_inf_nan_edge_cases():
    with pytest.raises(ValueError):
        lawrence_tension_id_adv_b88ab026e8e3(float('inf'))
    with pytest.raises(ValueError):
        lawrence_tension_id_adv_b88ab026e8e3(math.nan)
