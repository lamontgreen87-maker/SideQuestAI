import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
import lawrence_0cd7f7f01826
from lawrence_0cd7f7f01826 import *  # noqa: F401,F403
import math, pytest

def test_sparsity_range():
    for sparsity in [0.0, 0.5, 1.0]:
        gap = ban_die_tension(sparsity)
        assert math.isfinite(gap), f'Gap must be finite for sparsity={sparsity}'

@ pytest.mark.parametrize('sp', [0.25, 0.75])
def test_sparsity_edge_cases(sp):
    gap = ban_die_tension(sp)
    assert math.isfinite(gap) and gap >= 0.0, f'Non-negative gap expected for sp={sp}'

@ pytest.mark.parametrize('nan_inf', [math.nan, float('-inf'), float('inf')])
def test_sparsity_nan_inf(nan_inf):
    with pytest.raises(ValueError):
        ban_die_tension(nan_inf)

if __name__ == '__main__':
    import sys
    pytest.main(sys.argv[:1] + ['--tb=short'])
