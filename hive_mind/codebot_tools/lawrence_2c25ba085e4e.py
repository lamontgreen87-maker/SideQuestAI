import math
def is_finite_and_non_negative(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x >= 0

def add(a, b):
    """
    Add two numbers.

    Parameters:
        a (float): First number to be added.
        b (float): Second number to be added.

    Returns:
        float: The sum of the two input numbers.
    """
    return a + b
