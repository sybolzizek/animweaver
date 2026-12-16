import unittest

import numpy as np
from operators.portrait_run.geometry_audit import measures, rigid_residual
from operators.portrait_run.geometry_charts import section


class MeshChanges(unittest.TestCase):
    def setUp(self):
        self.p = np.vstack([np.eye(3), np.zeros(3)])

    def test_rigid_and_scale(self):
        b = self.p[:, [2, 0, 1]] + [1, 2, 3]
        np.testing.assert_allclose(rigid_residual(self.p, b), 0, atol=1e-10)
        self.assertGreater(rigid_residual(self.p, b * 1.2).mean(), 0.1)
        self.assertGreater(rigid_residual(self.p, -self.p).mean(), 0.1)

    def test_net_is_not_path_length(self):
        lens, report = measures(
            [self.p, self.p + [3, 4, 0], self.p], {"all": np.ones(4, bool)}
        )
        np.testing.assert_allclose(lens[:, 0], [5, 5, 0])
        self.assertEqual(report["all"]["stages"][2]["median"], 0)

    def test_section(self):
        cut = section(self.p, np.array([[0, 1, 2]]), 0, 0.25)
        self.assertEqual(cut.shape, (1, 2, 3))
        np.testing.assert_allclose(cut[0], [[0.25, 0.75, 0], [0.25, 0, 0.75]])
