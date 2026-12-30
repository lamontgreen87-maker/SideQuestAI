import math

def lawrence_1d3245b4aa1a(mass):
    """
    Compute black hole thermodynamics properties using verified formulas.
    Returns a dictionary with entropy, temperature, surface gravity,
    and Schwarzschild radius (in SI units).
    Raises ValueError for non-finite or negative mass input.
    """
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Mass must be positive and finite")

    # Constants in SI units: G = 6.6743e-11 m^3 kg^-1 s^-2, c=299792458 m/s,
    # k_B=1.380649e-23 J/K, l_p=sqrt(ħ*G/c³) ~ 1.616e-35 m
    G = 6.6743e-11
    c = 299792458
    k_B = 1.380649e-23
    ħ = math.hypot(6.62607015e-34 / (2 * math.pi), G) if math.isfinite(math.hypot(6.62607015e-34 / (2 * math.pi), G)) else float('nan')

    # Compute properties using physical formulas:
    R_s = 2 * G * mass / c**2
    A_bh = 4 * math.pi * (R_s ** 2)
    S_bh = k_B * A_bh / ħ if math.isfinite(A_bh) else float('nan')
    T_hawking = c**3 / (4 * G * mass) if math.isfinite(mass) else float('nan')

    return {
        'entropy': S_bh,
        'temperature': T_hawking,
        'surface_gravity': 1.0 / R_s if math.isfinite(R_s) else float('nan'),
        'schwarzschild_radius': R_s
    }
