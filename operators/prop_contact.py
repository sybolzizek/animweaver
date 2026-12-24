"""Fit a Rigify arm to an animated rigid prop with an invariant contact frame."""

import numpy as np
from .rigify_targets import aim, hinge, world_fk


def reach(rig, side, goal, blend, frame, prev):
    pb = rig.pose.bones
    names = [k + "_fk." + side for k in ["upper_arm", "forearm", "hand"]]
    a, b, c = [pb[n] for n in names]
    rest = np.array([x.bone.head_local[:] for x in [a, b, c]])
    point = np.array(a.head)
    end = np.array(c.head.lerp(goal.translation, blend))
    q = c.matrix.to_quaternion().slerp(goal.to_quaternion(), blend)
    old = [x.matrix.to_quaternion() for x in (a, b, c)]
    mid, tip, *_ = hinge(
        rest,
        point,
        end,
        np.array(b.head) - point,
        rest_pole=[1 if side == "L" else -1, 0.6, 0],
    )
    for j, n in enumerate(names):
        base = (
            np.array(old[j].to_matrix())
            @ np.array(pb[n].bone.matrix_local.to_quaternion().to_matrix()).T
        )
        if j < 2:
            delta = (
                aim(base @ (rest[j + 1] - rest[j]), (mid - point, tip - mid)[j]) @ base
            )
        else:
            delta = (
                np.array(q.to_matrix())
                @ np.array(c.bone.matrix_local.to_quaternion().to_matrix()).T
            )
        world_fk(rig, {n: delta}, frame, prev)
    return np.linalg.norm(np.array(c.head) - end)
