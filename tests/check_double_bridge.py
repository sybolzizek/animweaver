"""Validate a classic brow-bar retrofit against the original fitted eyewires."""

import numpy as np
from operators.optics_mount import bridge_pair, bridge_path, straighten_brow


def measure(ob):
    p = np.array([q.co[:3] for q in ob.data.splines[0].points])
    return p, (
        p[:, 2].max() - p[[0, -1], 2].mean()
    ) * ob.matrix_world.to_scale().z * 1000


def upgrade(anchor):
    low, top = bridge_pair(anchor)
    old, lower_mm = measure(low)
    prior, upper_mm = measure(top)
    new = straighten_brow(anchor)
    assert new == top
    straight, now = measure(new)
    np.testing.assert_array_equal(prior[[0, -1]], straight[[0, -1]])
    np.testing.assert_allclose(
        straight, np.linspace(*prior[[0, -1]], len(prior)), rtol=0, atol=1.0e-6
    )
    np.testing.assert_array_equal(measure(low)[0], old)
    assert lower_mm > 0
    assert abs(now) < 0.001
    return dict(
        brow=top.name,
        lower=low.name,
        before_mm=float(upper_mm),
        after_mm=float(now),
        nasal_mm=float(lower_mm),
    )


if __name__ == "__main__":
    a, b = np.array([-1, 0, 0]), np.array([1, 0, 0])
    for style in ["aviator", "double_arch"]:
        for upper in [False, True]:
            wire = bridge_path(a, b, 4.0, upper=upper, style=style)
            np.testing.assert_allclose(wire[[0, -1]], [a, b], atol=1.0e-6)
            assert (wire[:, 2].max() > 0) == (style == "double_arch" or not upper)
    print("Double bridge profiles passed")
