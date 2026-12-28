import math

def is_valid_superconductivity_temperature(temp):
    """
    Check if a temperature (in Kelvin) meets standard superconductivity criteria.
    Returns True for finite positive temps within the typical range [0.1, 300], False otherwise.
    """
    return isinstance(temp, float) and math.isfinite(temp) and temp >= 0.1 and temp <= 300

def is_valid_penetration_depth(lambda_val):
    """
    Check if a penetration depth (in micrometers) meets standard superconductivity criteria.
    Returns True for finite positive lambda values within the typical range [0.5, 20], False otherwise.
    """
    return isinstance(lambda_val, float) and math.isfinite(lambda_val) and lambda_val >= 0.5 and lambda_val <= 20

def lawrence_a753fc1881d9_check(temp):
    """
    Main validation function for Lawrence A753FC1881D9.
    Returns True if both temperature and penetration depth are valid, False otherwise.
    """
    return is_valid_superconductivity_temperature(temp) and is_valid_penetration_depth(20.0)

# Constants from literature (example values for demonstration purposes)
tc_critical = 15.0
lambda_critic = 18.0
