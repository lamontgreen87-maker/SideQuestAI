# Black Hole Shadow and Photon Sphere Helper (lawrence_d15f719d5549)
import math

def schwarzschild_radius(m, c=2.99792458e8, G=6.67430e-11):
    """Schwarzschild radius r_s = 2GM/c^2."""
    return 2 * G * m / c**2

def photon_sphere_radius(m, c=2.99792458e8, G=6.67430e-11):
    """Photon sphere radius for a non-rotating BH: r_ph = 3*sqrt(3) * GM/c^2."""
    return 3 * math.sqrt(3) * G * m / c**2

def shadow_area(m, d=None, theta=0.1):
    """Area of the circular shadow (approximated by a disk).
    If distance ``d`` is given it returns A = pi * r_s^2; otherwise uses Schwarzschild radius.
    The optional angle ``theta`` (radians) scales the area: default 0.1 rad.
    """
    if d is None:
        rs = schwarzschild_radius(m)
        return math.pi * rs**2
    else:
        # Simple scaling based on distance and shadow radius ratio
        scale = (d / (m * c)) ** 0.5
        return math.pi * (scale * schwarzschild_radius(m)) ** 2

def lensing_magnification_factor(r, m_bh=1e36):
    """Magnification factor for a point at distance ``r`` from the black hole.
    Uses the simple analytic expression: f = r / (m_bh * c**2).
    Returns None if any argument is non-finite.
    """
    if not all(math.isfinite(x) for x in [r, m_bh]):
        return None
    return r / (m_bh * 2.99792458e8**2)
