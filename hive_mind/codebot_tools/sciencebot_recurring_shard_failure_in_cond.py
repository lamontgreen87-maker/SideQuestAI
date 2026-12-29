import math

def compute_aux_pressure(tc_k):
    """
    Compute auxiliary pressure based on measured TC (Kelvin) and physical constants.
    Returns a numeric float representing the computed aux variable.
    """
    # Constants for computation
    k_b = 1.380649e-23  # Boltzmann constant in J/K
    h_bar = 6.582119564e-34  # Reduced Planck's constant in eV·s
    c = 299792458.0  # Speed of light in m/s

    aux_pressure = (tc_k * k_b) / h_bar * math.sqrt(1 + (h_bar ** 2) / (c ** 2))
    return float(aux_pressure)
