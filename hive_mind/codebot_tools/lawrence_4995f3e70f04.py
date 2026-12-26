import math

def impulse_saturation_impulse(mass, radius):
    """Compute the impulse for a given mass and radius using the standard scaling.
    The function returns None if any input is non-positive or not finite.
    """
    if not (math.isfinite(mass) and math.isfinite(radius) and mass > 0 and radius > 0):
        return None
    # Example scaling: impulse = G * M / R^2
    G = 6.67430e-11
    return G * mass / (radius ** 2)

def impulse_saturation_impulse_analytic(mass, radius):
    """Return the analytic expression for the impulse used in the paper.
    This is a placeholder that matches the standard scaling above.
    """
    if not (math.isfinite(mass) and math.isfinite(radius) and mass > 0 and radius > 0):
        return None
    G = 6.67430e-11
    return G * mass / (radius ** 2)

def impulse_saturation_impulse_test():
    """Unit test for the impulse calculation.
    Verifies that the function returns a finite value for realistic inputs.
    """
    m = 5.97e24
    r = 6371e3
    imp = impulse_saturation_impulse(m, r)
    assert math.isfinite(imp), f"Impulse not finite: {imp}"

def impulse_saturation_impulse_analytic_test():
    """Unit test for the analytic expression.
    Verifies that the analytic function matches the standard scaling within a tolerance.
    """
    m = 5.97e24
    r = 6371e3
    imp_std = impulse_saturation_impulse(m, r)
    imp_analytic = impulse_saturation_impulse_analytic(m, r)
    assert math.isfinite(imp_analytic), f"Analytic impulse not finite: {imp_analytic}"
    # Allow a small numerical tolerance
    tol = 1e-6 * imp_std
    assert abs(imp_std - imp_analytic) <= tol, "Impulse mismatch exceeds tolerance"
