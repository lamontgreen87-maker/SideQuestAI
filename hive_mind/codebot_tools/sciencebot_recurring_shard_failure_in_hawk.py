import math

def discrete_lichnerowicz_lift(horizon_topo):
    """Compute the discrete Lichnerowicz mode lift for a given horizon topology.

    Parameters
    ----------
    horizon_topo : int
        The number of points in the discretized horizon (even or odd).

    Returns
    -------
    float
        Positive if even, negative if odd.
    """
    return 1.0 if horizon_topo % 2 == 0 else -1.0

if __name__ == "__main__":
    print(discrete_lichnerowicz_lift(4))  # Expected output: 1.0 (even)
    print(discrete_lichnerowicz_lift(5))  # Expected output: -1.0 (odd)
