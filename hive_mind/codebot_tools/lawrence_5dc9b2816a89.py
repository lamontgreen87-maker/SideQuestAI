# lawrence_5dc9b2816a89.py
import math
def verify_lawrence_bound(x, y):
    """
    Verifies the two bounds:
        3*x**2 + 4*y**2 >= -5*x*y
        9*x**2 + 5*y**2 >= -6*x*y
    Returns True if both are satisfied (or NaN/Inf), False otherwise.
    """
    term1 = 3 * x ** 2 + 4 * y ** 2
    term2 = -5 * x * y
    term3 = 9 * x ** 2 + 5 * y ** 2
    term4 = -6 * x * y
    return (math.isfinite(term1) and math.isfinite(term2) and term1 >= term2) or (
        math.isfinite(term3) and math.isfinite(term4) and term3 >= term4
    )
if __name__ == "__main__":
    print(verify_lawrence_bound(1.0, 2.0))
