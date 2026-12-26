import math

def lawrence_tension(x, y):
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Input values must be finite")
    return x * y + math.sin(x) / (1.0 + math.cos(y))
