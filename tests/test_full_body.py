import unittest
import numpy as np
from operators.body_bind import contact_drift
from operators.full_body import Body, Goal, plant, coordinate, Coupling, shoulder_girdle


class TestBody(unittest.TestCase):
    def test_sole(self):
        samples = np.array([[[1, 0, 1], [0, 1, 1]], [[1, 0, 0], [3, 5, 3]]])
        drift = contact_drift(samples)
        self.assertEqual(drift["slide"], [0, 5])
        self.assertEqual(drift["lift"], [0, 2])
        self.assertEqual(drift["sink"], [0, 1])

    def setUp(self):
        self.b = Body(
            {
                "base": (None, [0, 0, 0], None),
                "neck": ("base", [0, 0, 1], None),
                "skip": ("neck", [0, 0, 1.1], None),
                "head": ("skip", [0, 0, 1.2], None),
                "leg": ("base", [0, 0, -0.1], None),
            },
            ["base", "neck", "head", "leg"],
        )

    def test_jacobian(self):
        q = np.random.default_rng(134).normal(0, 0.44, self.b.zero.shape)
        markers = [
            ("head", [0.2, 0, 2], False),
            ("skip", [1, 2, 0], True),
            ("leg", [0, 0, -1], False),
        ]
        x, J = self.b.evaluate(q, markers, True)
        for d, j in zip(np.eye(q.size), J.T):
            dx = (self.b.evaluate(q + 1e-6 * d.reshape(q.shape), markers) - x) / 1e-6
            np.testing.assert_allclose(dx, j.T, atol=2e-6)

    def test_turn(self):
        goals = plant("base", [0, 0, 0], 30) + [
            Goal("head", [1, 0, 0], [0, 1, 0], 2, True)
        ]
        q, r = self.b.solve(
            goals, couplings=coordinate(["neck", "head"], [1, 2], 2), stiffness=0.01
        )
        self.assertLess(max(r["errors"]), 0.0002)
        self.assertAlmostEqual(
            q[self.b.names.index("head") + 1, 2], np.pi / 3, places=3
        )

    def test_balance(self):
        goal = Goal("base", [0, 0, 0], [1, 0, 0])
        for order in (1, -1):
            q, r = self.b.solve(
                [goal],
                masses=[("base", [0, 0, 0], 1)],
                support=[[-0.1, -1], [0.1, -1], [0.1, 1], [-0.1, 1]][::order],
                balance=100,
            )
            self.assertLess(abs(r["support_margin"]), 0.0001)
            self.assertAlmostEqual(q[0, 0], 0.1, places=3)

    def test_limit(self):
        q, r = self.b.solve(
            [Goal("base", [0, 0, 0], [1, 0, 0])], limits={None: (-0.3, 0.3)}
        )
        self.assertAlmostEqual(q[0, 0], 0.3)
        self.assertGreater(r["errors"][0], 0.69)
        self.assertIn([0, 0], r["at_limit"])

    def test_shoulders(self):
        for side in (1, -1):
            links = shoulder_girdle("arm", ["clavicle", "scapula"], [side, 0, 0])
            v = sum(k.mapping @ [-0.6, 0, 0] for k in links)
            self.assertGreater(np.cross(v, [side, 0, 0])[2], 0)
            self.assertLess(np.cross(v, [side, 0, 0])[1], 0)
        with self.assertRaises(ValueError):
            shoulder_girdle("arm", ["a", "b"], [0, 0, 1])

    def test_invalid(self):
        g = Goal("head", [0, 0, 1], [1, 0, 1])
        for args in [
            dict(support=[[0, 0], [0, 0], [1, 1]]),
            dict(limits={"neck": (1, 0)}),
            dict(couplings=[Coupling("neck", "neck")]),
            dict(stiffness=-1),
        ]:
            with self.assertRaises(ValueError):
                self.b.solve([g], **args)
        with self.assertRaises(ValueError):
            Body({"x": ("y", [0] * 3, None)}, ["x"])
