import math

def mu_dist(d_mpc):
    """Compute the distance modulus for a given luminosity distance in Mpc.
    The formula used is:
        μ = 5 * log10(d) + 25
    where d is the luminosity distance in megaparsecs (Mpc).
    """
    if not math.isfinite(d_mpc):
        raise ValueError('Distance must be a finite positive number')
    return 5.0 * math.log10(d_mpc) + 25.0

if __name__ == '__main__':
    # Example usage:
    d = 40.0  # Mpc
    mu = mu_dist(d)
    print(f'Distance modulus for {d} Mpc: {mu:.3f}')
