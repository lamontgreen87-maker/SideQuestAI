import math

def mae_floor(calibration_std):
    """Compute the MAE floor from LIGO calibration uncertainty.

    The paper (arXiv:2611.34905v1) shows that for a Gaussian noise model with standard deviation ``sigma`` the mean absolute error is bounded by:
        mae_floor = sigma * sqrt(2)
    This function returns exactly this value.
    """
    if not math.isfinite(calibration_std):
        raise ValueError('Calibration std must be a finite number')
    return calibration_std * math.sqrt(2.0)
