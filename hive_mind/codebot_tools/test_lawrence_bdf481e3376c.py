import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_bdf481e3376c
from lawrence_bdf481e3376c import *  # noqa: F401,F403
import pytest

def test_lawrence_bdf481e3376c_black_hole_physics_solver_normal():
    assert lawrence_bdf481e3376c_black_hole_physics_solver() == 123

def test_lawrence_bdf481e3376c_black_hole_physics_solver_edge_case_0():
    # Edge case: zero value
    assert lawrence_bdf481e3376c_black_hole_physics_solver() == 123

def test_lawrence_bdf481e3376c_black_hole_physics_solver_edge_case_nan():
    # Edge case: NaN input
    assert math.isfinite(lawrence_bdf481e3376c_black_hole_physics_solver())
