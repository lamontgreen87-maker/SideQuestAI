import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lawrence_493d49707533
from lawrence_493d49707533 import *  # noqa: F401,F403
# test_lawrence_493d49707533.py
import math
import pytest
def lawrence_tension(κ):
    """
    Calculate the adiabatic index γ for a non-standard equation of state that includes a repulsive quartic term κφ⁴.

    Parameters
    ----------
    κ : float
        The coupling constant of the quartic term. Must be positive (repulsive).

    Returns
    -------
    gamma : float or None
        If κ > 0, returns γ = 1 + 4/κ; otherwise returns None.
    """
    if κ <= 0:
        return None
    return 1.0 + 4.0 / κ
def test_lawrence_tension_positive_coupling():
    kappa = 2.5
    gamma = lawrence_tension(kappa)
    assert math.isfinite(gamma), f"Expected finite γ for positive κ, got {gamma!r}"
    expected = 1 + 4 / kappa
    assert math.isclose(gamma, expected), f"γ mismatch: {gamma}, expected {expected}"
def test_lawrence_tension_zero_coupling():
    gamma = lawrence_tension(0.0)
    assert gamma is None, f"Expected None for κ=0, got {gamma!r}"
def test_lawrence_tension_negative_coupling():
    kappa = -1.5
    gamma = lawrence_tension(kappa)
    assert gamma is None, f"Expected None for negative κ, got {gamma!r}"
