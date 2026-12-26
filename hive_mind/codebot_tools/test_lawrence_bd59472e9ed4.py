import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_bd59472e9ed4
from lawrence_bd59472e9ed4 import *  # noqa: F401,F403
import math
import pytest
def test_schwarzschild_radius():
    M = 1.0
    r_s = schwarzschild_radius(M)
    assert math.isclose(r_s, 2.0 * math.sqrt(1.0), rel_tol=1e-9)

def test_frame_dragging_radius_valid():
    a = 0.5
    M = 1.0
    r_fd = frame_dragging_radius(a, M)
    assert math.isclose(r_fd, 2.0 * (1.0 + math.sqrt(1.0 - a**2 / M**2)), rel_tol=1e-9)

def test_frame_dragging_radius_invalid_spin():
    a = 1.5
    M = 1.0
    r_fd = frame_dragging_radius(a, M)
    assert r_fd is None

def test_penrose_process_efficiency_valid():
    M = 1.0
    r_in = 3.0 * math.sqrt(2)  # outside horizon but inside ergosphere for a=0
    eta = penrose_process_efficiency(M, r_in)
    assert math.isclose(eta, (M - 1.0 / (r_in**2)) / M, rel_tol=1e-9)

def test_penrose_process_efficiency_invalid_radius():
    M = 1.0
    r_in = M * 0.5
    eta = penrose_process_efficiency(M, r_in)
    assert eta is None
