import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from lawrence_6cf1edcce3a1 import query_complexity, math

def test_query_complexity():
    N = 1024.0
    for c in range(1, 5):
        q = query_complexity(c, N)
        assert isinstance(q, float), f"Return type must be float (got {type(q)})"
        assert math.isfinite(q) and q > 0, "Query count must be positive and finite"

    # Edge cases
    with pytest.raises(ValueError):
        query_complexity(-1, N)
    with pytest.raises(ValueError):
        query_complexity(3, -5.0)
    with pytest.raises(ValueError):
        query_complexity(3, math.nan)
    with pytest.raises(ValueError):
        query_complexity(3, 0.0)

if __name__ == "__main__":
    pytest.main(['-v', '-k', 'test_query_complexity'])
