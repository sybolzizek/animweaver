import unittest
from importlib.util import find_spec
import numpy as np
from operators.stance import hinge, pivot, contact_hull, pressure, balance, pin_chain
from operators.full_body import Body


class TestChains(unittest.TestCase):
    def test_forward_and_limits(self):
        rest = np.array([[0, 0, 2], [0.2, 0, 1], [0, 0, 0]], float)
        a = np.array([1.0, 0, 2])
        mid, end, U, V = hinge(
            rest,
            a,
            [[1, 0, -2], [1, 0, 1.99]],
            [0, -1, 0],
            rest_pole=[1, 0, 0],
            flex=(0.1, 2.3),
        )
        np.testing.assert_allclose(a + U @ (rest[1] - rest[0]), mid, atol=1e-10)
        np.testing.assert_allclose(mid + V @ (rest[2] - rest[1]), end, atol=1e-10)
        self.assertTrue((mid[:, 1] < 0).all())
        np.testing.assert_allclose(
            ((mid - a) * (end - mid)).sum(1) / 1.04, np.cos([0.1, 2.3])
        )
        for R in (U, V):
            np.testing.assert_allclose(np.linalg.det(R), 1.0)
        with self.assertRaises(ValueError):
            hinge(rest, a, [1, 0, 0], [0, 0, 1], rest_pole=[1, 0, 0])

    def test_pivot(self):
        R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        a, p = np.array([0, 0, 1]), np.array([0, -1, 0])
        np.testing.assert_allclose(pivot(a, p, R) + R @ (p - a), p)


@unittest.skipUnless(find_spec("scipy"), "optional scipy")
class TestContacts(unittest.TestCase):
    def setUp(self):
        self.foot = np.array(
            [[-0.04, -0.11], [0.04, -0.11], [0.04, 0.07], [-0.04, 0.07]]
        )
        self.samples = np.tile([0.095, 0, 0.9], (32, 1, 1))
        self.support = [self.foot] * 32

    def test_contact_switch(self):
        other = self.foot + [0.2, 0]
        hull = contact_hull(self.foot, other)
        a, b = contact_hull(self.foot, None), contact_hull(None, other)
        cop, F, m = pressure(self.samples, [75], [hull] * 10 + [a] * 12 + [b] * 10, 24)
        np.testing.assert_allclose(cop[:, 0], 0.095)
        np.testing.assert_allclose(F[:, 2], 75 * 9.81)
        self.assertTrue((m[:10] > 0).all() and (m[10:] < 0).all())
        with self.assertRaises(ValueError):
            contact_hull(None)
        with self.assertRaises(ValueError):
            contact_hull(np.zeros((4, 2)))
        with self.assertRaises(ValueError):
            pressure(self.samples, [75], [], 24)
        self.samples[12, 0, 2] += 0.2
        with self.assertRaises(ValueError):
            pressure(self.samples, [75], self.support, 24)

    def test_pin(self):
        bones = {
            "base": (None, [0, 0, 0], None),
            "a": ("base", [0, 0, 2], None),
            "b": ("a", [0.4, 0, 1], None),
            "c": ("b", [0, 0, 0], None),
        }
        body = Body(bones, bones)
        poses = np.zeros((3, *body.zero.shape))
        poses[:, 1, 2] = 0.35
        dst = [0.3, 0.4, 0.2]
        q, err = pin_chain(body, poses, "abc", dst, [0, 0.5, 1])
        np.testing.assert_array_equal(poses[0], q[0])
        markers = [("c", [0, 0, 0], False), ("c", [1, 0, 0], True)]
        result = np.array([body.evaluate(x, markers) for x in q])
        np.testing.assert_allclose(
            result[:, 0], np.array([0, 0.5, 1])[:, None] * dst, atol=1e-9
        )
        np.testing.assert_allclose(result[2, 1], result[0, 1], atol=1e-9)
        self.assertLess(err.max(), 1e-10)
        _, err = pin_chain(body, poses, "abc", [0, 0, -5], 1)
        self.assertGreater(err.min(), 4.0)

    @unittest.skipUnless(find_spec("osqp"), "optional OSQP")
    def test_balance_mixed_support(self):
        points = np.concatenate([self.samples, np.zeros_like(self.samples)], axis=1)
        feet = [contact_hull(self.foot, self.foot + [0.15, 0])] * 8
        contacts = feet + self.support[:16] + feet
        correction = balance(
            points, [70, 5], contacts, 24, response=[1, 0], margin=0.005
        )
        points[:, 0, :2] += correction
        _, F, m = pressure(points, [70, 5], contacts, 24)
        self.assertGreater(m.min(), 0.00495)
        self.assertLess(np.max(np.linalg.norm(F[:, :2], axis=1) / F[:, 2]), 0.75)
        with self.assertRaises(ValueError):
            balance(self.samples, [70], self.support, 24, max_shift=0.001)
