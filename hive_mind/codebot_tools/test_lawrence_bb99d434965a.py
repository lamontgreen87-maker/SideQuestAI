import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
import lawrence_bb99d434965a
from lawrence_bb99d434965a import *  # noqa: F401,F403
import math, json, os, sys

def test_lawrence_tension():
    assert lawrence_tension(2) == 2.0
    assert math.isclose(lawrence_tension(math.inf), float('inf'))
    with pytest.raises(TypeError):
        lawrence_tension(None)

if __name__ == "__main__":
    test_lawrence_tension()
