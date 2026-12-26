import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
#!/usr/bin/env python3
import math
from lawrence_8e2fb0eba2a2 import lawrence_drift
def test_lawrence_drift_normal():
    size = 1000
    r, lb, ub = lawrence_drift(size)
    assert math.isfinite(r) and math.isfinite(lb) and math.isfinite(ub), "Result must be finite"
    assert lb <= r <= ub, f"Out of bounds: {r} not in [{lb}, {ub}]"
def test_lawrence_drift_edge_small():
    size = 10
    r, _, _ = lawrence_drift(size)
    assert math.isfinite(r), "Result must be finite for small arrays"
def test_lawrence_drift_edge_large():
    size = 5_000_000
    r, lb, ub = lawrence_drift(size)
    assert math.isfinite(r) and math.isfinite(lb) and math.isfinite(ub), "Result must be finite for large arrays"
def test_lawrence_drift_edge_zero():
    size = 1
    r, _, _ = lawrence_drift(size)
    assert math.isfinite(r), "Result must be finite when array size is 1"
