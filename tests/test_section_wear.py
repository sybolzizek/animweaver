import numpy as np
from unittest import TestCase
from tempfile import TemporaryDirectory
from pathlib import Path
from operators.section_wear import Course, measure, draft, export, wear


class TestFit(TestCase):
    def setUp(self):
        theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        self.form = measure(
            np.vstack(
                [
                    np.column_stack(
                        [
                            0.12 * np.sin(theta),
                            0.12 * np.cos(theta),
                            np.full_like(theta, z),
                        ]
                    )
                    for z in (1.0, 1.2, 1.4)
                ]
            ),
            dict(low=1.0, waist=1.2, high=1.4),
        )

    def test_roundtrip(self):
        self.assertAlmostEqual(self.form.measures["waist"]["width"], 0.24)
        p = draft(
            self.form,
            [
                Course("base", "low", "waist", 4),
                Course("upper", "waist", "high", 4, join=True),
            ],
            panels=6,
            columns=3,
        )
        with TemporaryDirectory() as td:
            file = Path(td) / "layer"
            r = export(file, p, dict(waist=p.parts["base-00"][0][-1]))
            self.assertEqual(r["boundary_edges"], 36)
            t = np.tile(np.eye(4), (2, 1, 1))
            xyz, f, uv, g = wear(file.with_suffix(".npz"), t, support=1)
            self.assertEqual(xyz.shape, (1, 162, 3))
            self.assertEqual(uv.shape[:2], f.shape)
            np.testing.assert_array_equal(g["base-00"][-1], g["upper-00"][0])
            t[1, 0, 0] = 2
            with self.assertRaises(ValueError):
                wear(file.with_suffix(".npz"), t, support=1)

    def test_bad_join(self):
        with self.assertRaises(ValueError):
            draft(self.form, [Course("bad", "low", "waist", 5, join=True)])

    def test_reversal(self):
        with self.assertRaises(ValueError):
            draft(self.form, [Course("bad", "low", "waist", 5, edge=lambda x: -0.3)])
