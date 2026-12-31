import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_98f013a29f22
from lawrence_98f013a29f22 import *  # noqa: F401,F403
import math
import pytest

def test_lawrence_tension_id():
    assert lawrence_tension_id() == 't_cb_98f013a29f22'

@ pytest.mark.parametrize('x', [math.nan, math.inf])
def test_isfinite(x):
    assert not math.isfinite(x)
