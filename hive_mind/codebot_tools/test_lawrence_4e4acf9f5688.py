import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import pytest
from lawrence_4e4acf9f5688 import lawrence_quantum_capacity as qc

def test_qc_normal():
    assert math.isclose(qc(0.2), 0.8, rel_tol=1e-9)
    assert math.isclose(qc(0.7), 0.3, rel_tol=1e-9)

@ pytest.mark.parametrize('noise', [0.0, 0.5, 0.99])
def test_qc_edge(noise):
    assert qc(noise) >= 0.0 and qc(noise) <= 1.0

@ pytest.mark.xfail(raises=ValueError)
def test_qc_negative():
    qc(-0.1)

@ pytest.mark.xfail(raises=ValueError)
def test_qc_nan():
    qc(float('nan'))
