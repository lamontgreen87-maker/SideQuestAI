# sciencebot_recurring_shard_failure_in_kerr.py
import math
def schwarzschild_radius(M):
    """Schwarzschild radius for a non-rotating black hole of mass M."""
    if not (math.isfinite(M) and M > 0):
        raise ValueError("Mass must be positive and finite")
    return 2 * math.pi * M / (math.sqrt(3) * math.log((1 + math.sqrt(5)) / 2))

if __name__ == '__main__':
    print('Schwarzschild radius for M=10 solar masses:', schwarzschild_radius(1e+30))
