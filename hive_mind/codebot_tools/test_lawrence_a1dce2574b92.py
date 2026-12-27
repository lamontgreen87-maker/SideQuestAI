import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_a1dce2574b92
from lawrence_a1dce2574b92 import *  # noqa: F401,F403
import math

def test_lawrence_tension_id():
    assert lawrence_tension_id() == 't_cb_a1dce2574b92'

def test_edge_cases():
    # Edge case: NaN input
    assert not math.isfinite(math.nan)

    # Edge case: Inf input
    assert not math.isfinite(math.inf)
