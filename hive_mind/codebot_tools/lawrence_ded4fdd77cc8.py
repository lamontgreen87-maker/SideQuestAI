import math

def shielding_efficiency(core_mass_fraction):
    """
    Return the mean shielding efficiency for a given core mass fraction.
    The function implements the nonlinearity described in the paper:
        f = 4.11 * (core_mass_fraction < 0.05) + 1390.3 * (core_mass_fraction > 0.1)
    If the input is not a finite number, return NaN.
    """
    if math.isfinite(core_mass_fraction):
        if core_mass_fraction < 0.05:
            return 4.11
        elif core_mass_fraction > 0.1:
            return 1390.3
        else:
            # Linear transition region (optional)
            return 4.11 + (1390.3 - 4.11) * ((core_mass_fraction - 0.05) / (0.1 - 0.05))
    else:
        return float('nan')
