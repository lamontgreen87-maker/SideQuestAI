import math

def compute_shard_failure_rate(alpha, tau_c):
    """
    Compute the shard failure rate for a given alpha and tau_c.

    Parameters
    ----------
    alpha : float
        The scaling factor for the shard size distribution.
    tau_c : float
        The critical time scale for shard formation.

    Returns
    -------
    float
        The shard failure rate.
    """
    if not math.isfinite(alpha) or not math.isfinite(tau_c):
        raise ValueError("alpha and tau_c must be finite")
    return alpha * tau_c

if __name__ == "__main__":
    # Example usage (can be removed in production)
    rate = compute_shard_failure_rate(0.5, 10.0)
    print(f"Shard failure rate: {rate}")
