import math

def lawrence_tension(value):
    """Compute the tension for a given value using the formula T = sqrt(1 - v^2)."""
    if not math.isfinite(value) or abs(value) > 1.0:
        raise ValueError("Input must be finite and within [-1, 1]")
    return math.sqrt(1 - value**2)

if __name__ == "__main__":
    print(lawrence_tension(0.8))
