# lawrence_20286f8619ae.py – Helper for the positivity kernel of the Lawrence–Tension lemma.

import math

def is_positive(x):
    """Return True if x > 0, False otherwise. Handles NaN and Inf gracefully."""
    return math.isfinite(x) and x > 0

# Example usage:
if __name__ == '__main__':
    test_values = [1.5, -2.3, 0.0, float('nan'), float('inf')]
    for v in test_values:
        print(f'{v}: {is_positive(v)}')
