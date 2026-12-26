import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
from lawrence_d15f719d5549 import schwarzschild_radius, photon_sphere_radius, shadow_area, lensing_magnification_factor

def test_schwarzschild():
    m = 1e36  # kg (example mass)
    rs = schwarzschild_radius(m)
    assert math.isclose(rs, 2 * 6.67430e-11 * m / 2.99792458e8**2), "Schwarzschild radius mismatch"

def test_photon_sphere():
    m = 1e36
    rp = photon_sphere_radius(m)
    assert math.isclose(rp, 3 * math.sqrt(3) * 6.67430e-11 * m / 2.99792458e8**2), "Photon sphere radius mismatch"

def test_shadow_area():
    m = 1e36
    area = shadow_area(m)
    expected = math.pi * (2 * 6.67430e-11 * m / 2.99792458e8**2) ** 2
    assert math.isclose(area, expected), "Shadow area mismatch"

def test_lens_magnification():
    r = 1e9 * 2.99792458e8  # distance in meters (example)
    m_bh = 1e36
    f = lensing_magnification_factor(r, m_bh=m_bh)
    expected = r / (m_bh * 2.99792458e8**2)
    assert math.isclose(f, expected), "Magnification factor mismatch"

def test_lens_nan():
    f = lensing_magnification_factor(float('nan'))
    assert f is None, "NaN input should return None"

if __name__ == '__main__':
    for name, func in globals().items():
        if name.startswith('test_'):
            try:
                func()
                print(f'PASS: {name}')
            except Exception as e:
                print(f'FAIL: {name} - {e}')
