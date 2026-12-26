import math

def load_gwtc_catalog():
    """Load the GWTC catalog (mock implementation)."""
    return [
        {'redshift': 0.1, 'luminosity_distance': 400e6},
        {'redshift': 0.2, 'luminosity_distance': None},
        {'redshift': math.nan, 'luminosity_distance': 500e6}
    ]

if __name__ == '__main__':
    catalog = load_gwtc_catalog()
    valid_events = [e for e in catalog if all(math.isfinite(e.get(k)) for k in ['redshift', 'luminosity_distance'])]
    print(f"Valid events: {len(valid_events)}")
