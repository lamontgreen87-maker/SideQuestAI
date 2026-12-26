# sciencebot_recurring_shard_failure_in_nonl.py
import math

def compute_omega(delta_t):
    """Compute the angular frequency omega from a time step delta_t.

    Parameters
    ----------
    delta_t : float
        Time step in seconds.

    Returns
    -------
    omega : float
        Angular frequency in radians per second.
    """
    if not math.isfinite(delta_t) or delta_t <= 0:
        raise ValueError('delta_t must be a positive finite number')
    return (2 * math.pi) / delta_t

if __name__ == '__main__':
    dt = 1.0
    omega = compute_omega(dt)
    print(f'Angular frequency: {omega:.6f} rad/s')
