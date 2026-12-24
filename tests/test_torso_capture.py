from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.torso_capture import detail_normals, register


def test_mask_preserves_constant_normals():
    mask = np.zeros((80, 80), bool)
    mask[4:-4, 4:-4] = True
    normals = mask[..., None] * np.array([0.0, 0.0, -1.0])
    result = detail_normals(normals, mask, 4.0)
    np.testing.assert_allclose(result, normals)


def test_view_axes():
    mask = np.zeros((100, 100), bool)
    mask[10:, 10:90] = True
    data = dict(
        mask=mask,
        depth=np.ones_like(mask),
        confidence=mask,
        normals=np.zeros((100, 100, 3)),
    )
    p = np.array([[-2, 0, 0], [2, 0, 0], [1, 0, 1], [0, 0, 0]], float)
    obs = register(p, np.zeros(3), 1, [data] * 3)
    np.testing.assert_allclose(
        [v.view.axis for v in obs], [[0, -1, 0], [0, 1, 0], [1, 0, 0]]
    )
