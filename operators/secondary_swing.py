"""Filter free FK chains in torso-relative space without changing constrained limbs."""

import numpy as np


def follow(local_quaternions, freedom, *, fps=24, lag=0.045, softness=0.084):
    from mathutils import Quaternion

    q = np.asarray(local_quaternions, float).copy()
    if (
        q.ndim != 2
        or q.shape[1] != 4
        or not 0 <= freedom <= 1
        or fps <= 0
        or softness <= 0
    ):
        raise ValueError("invalid angular track")
    out = []
    for i in range(len(q)):
        t = (np.arange(len(q)) - i) / fps + lag
        w = np.exp(-0.5 * (t / softness) ** 2)
        m = (q.T * w) @ q
        v = np.linalg.eigh(m)[1][:, -1]
        if v[0] < 0:
            v = -v
        rot = Quaternion().slerp(Quaternion(v), freedom)
        if out and out[-1].dot(rot) < 0:
            rot.negate()
        out.append(rot)
    return out
