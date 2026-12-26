import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from lawrence_dbf8a0022bfd import lawrence_dbf8a0022bfd

def test_lawrence_dbf8a0022bfd_normal():
    assert lawrence_dbf8a0022bfd(4.66e-7) == True, 'Normal luminosity should pass'

def test_lawrence_dbf8a0022bfd_zero():
    assert lawrence_dbf8a0022bfd(0.0) == True, 'Zero luminosity should pass'

def test_lawrence_dbf8a0022bfd_negative():
    assert lawrence_dbf8a0022bfd(-1.0) == False, 'Negative luminosity should fail'

def test_lawrence_dbf8a0022bfd_nan():
    import math
    nan = float('nan')
    assert lawrence_dbf8a0022bfd(nan) == False, 'NaN luminosity should fail'

def test_lawrence_dbf8a0022bfd_inf():
    import math
    inf = float('inf')
    assert lawrence_dbf8a0022bfd(inf) == False, 'Infinity luminosity should fail'
