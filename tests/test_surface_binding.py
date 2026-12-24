from math import sin, cos, dist
from unittest import TestCase
from operators.surface_binding import fitted_band
from operators.tailored_surface import sweep, profile


class BindingTests(TestCase):
    def test_diagonal_on_tapered_panel(self):
        def cross(v, t):
            r = 0.078 + 0.12 * v
            return (r * sin(2 * t), -0.77 * r * cos(2 * t), 1 - v)

        strip = fitted_band(cross, lambda v: 0.45 - v, 0.069)
        for j in range(41):
            pts = [strip(i / 80, j / 40) for i in range(81)]
            width = sum(dist(a, b) for a, b in zip(pts, pts[1:]))
            self.assertLess(abs(width - 0.069), 0.0001)

    def test_too_small(self):
        with self.assertRaises(ValueError):
            fitted_band(lambda v, t: (t * 0.02, 0, v), lambda v: 0, 0.07)(0, 0)

    def test_closure(self):
        surface = sweep(
            [
                (0, 0, 0, 0, 0.1, 0.2),
                (0.2, 0, 0, 0.5, 0.13, 0.13),
                (1, 0.1, 0.1, 1, 0.22, 0.19),
            ]
        )
        for j in range(60):
            self.assertLess(dist(surface(0, j / 60), surface(1, j / 60)), 1e-10)
        with self.assertRaises(ValueError):
            profile([(1, 0.1), (1, 0.4)])
