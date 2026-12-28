import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_2c25ba085e4e
from lawrence_2c25ba085e4e import *  # noqa: F401,F403
import pytest
def test_is_finite_and_non_negative():
    assert is_finite_and_non_negative(5) == True
    assert is_finite_and_non_negative(-3) == False

def test_add_positive_numbers():
    assert add(2, 3) == 5.0

def test_add_negative_numbers():
    assert add(-1, -4) == -5.0
