# lawrence_d563e823bb1d.py
import math
def compute_mgii_limit(z, sec1_out):
    """Compute the MgII absorption upper limit for a given redshift.

    Parameters
    ----------
    z : float
        Redshift of the source (must be non-negative).
    sec1_out : float
        The SEC1_OUT value (339.1 in the example).

    Returns
    -------
    float
        The computed MgII absorption upper limit.
    """
    if not math.isfinite(z) or z < 0:
        raise ValueError('Redshift must be a non-negative finite number')
    return sec1_out * (1 + z) ** 2
