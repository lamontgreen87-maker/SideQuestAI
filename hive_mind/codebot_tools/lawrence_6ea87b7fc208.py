import math

def compute_gravitational_wave_strain(mass1_kg: float, mass2_kg: float) -> float:
    """
    Compute gravitational wave strain using Newtonian gravity approximation.

    Parameters:
        mass1_kg (float): Mass of the first object in kilograms
        mass2_kg (float): Mass of the second object in kilograms

    Returns:
        float: Gravitational wave strain value

    Raises:
        ValueError: If any input is not a finite number or if both masses are zero.
    """
    for mass in [mass1_kg, mass2_kg]:
        if not math.isfinite(mass):
            raise ValueError(f"Input {mass} must be a finite number")

    # Guard against divide-by-zero when both masses are exactly zero.
    if abs(mass1_kg) < 1e-9 and abs(mass2_kg) < 1e-9:
        raise ValueError("Both masses cannot be zero.")

    return abs((math.sqrt(8 * math.pi) / (mass1_kg + mass2_kg)) ** 2)

if __name__ == "__main__":
    print(compute_gravitational_wave_strain(1e-20, 1e-20))
