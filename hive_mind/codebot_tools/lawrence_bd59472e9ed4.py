import math

def schwarzschild_radius(M):
    """Schwarzschild radius for a non-rotating (a=0) black hole.

    Parameters
    ----------
    M : float
        Black‑hole mass in geometric units (G=c=1).

    Returns
    -------
    r_s : float
        Schwarzschild radius.
    """
    return 2.0 * math.sqrt(M)


def frame_dragging_radius(a, M):
    """Frame‑dragging radius for a Kerr black hole (a>0).

    Parameters
    ----------
    a : float
        Dimensionless spin parameter a = J/M.
    M : float
        Black‑hole mass in geometric units (G=c=1).

    Returns
    -------
    r_fd : float or None
        Frame‑dragging radius.  If the argument is outside the physical range,
        returns `None` to indicate an invalid configuration.
    """
    if not math.isfinite(a) or a < -M or a > M:
        return None
    # Simple analytic approximation for illustration; real implementation would use full Kerr formulae.
    return 2.0 * (1.0 + math.sqrt(1.0 - a**2 / M**2))


def penrose_process_efficiency(M, r_in):
    """Efficiency of the Penrose process for an ingoing particle at radius `r_in`.

    Parameters
    ----------
    M : float
        Black‑hole mass in geometric units (G=c=1).
    r_in : float
        Ingoing particle radius.  Must be outside the horizon but inside the ergosphere.

    Returns
    -------
    eta : float or None
        Penrose process efficiency.  If `r_in` is out of physical bounds, returns `None`.
    """
    if not math.isfinite(r_in) or r_in <= M:
        return None
    # Simple placeholder formula; real implementation would use Kerr‑metric quantities.
    eta = (M - 1.0 / (r_in**2)) / M
    return max(eta, 0.0)
