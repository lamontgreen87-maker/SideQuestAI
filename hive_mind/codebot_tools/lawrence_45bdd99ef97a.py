# lawrence_45bdd99ef97a.py
import math
def eta_rad(m1, m2):
    """Return the radiated mass fraction for a binary with component masses m1 and m2.
    Uses the simple analytic approximation: η = (m1*m2)/(m1+m2)**2.
    The function ensures that both inputs are positive real numbers; if not,
    it returns NaN to indicate an invalid input.
    """
    # Ensure positive, finite masses
    if not math.isfinite(m1) or m1 <= 0:
        return float('nan')
    if not math.isfinite(m2) or m2 <= 0:
        return float('nan')
    total_mass = m1 + m2
    # Guard against division by zero (though the condition is already enforced above)
    if total_mass == 0.0:
        return float('nan')
    eta = (m1 * m2) / (total_mass ** 2)
    return eta
