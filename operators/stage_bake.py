"""Bake multiple independent articulated tracks from a shared stage clock."""

import numpy as np
from mathutils import Matrix
from .rigify_targets import aim, bake_targets
from .stance import hinge


def R(axis, x):
    return np.asarray(Matrix.Rotation(np.radians(x), 3, axis))


def bake_stage(rigs, data, profiles, i, f, past):
    cases = {}
    for k, r in rigs.items():
        side = profiles[k]
        root, feet, pelvis, chest, head, hands, air = [
            data[k + n][i]
            for n in ["root", "feet", "pelvis", "chest", "head", "hands", "air"]
        ]
        pb = r.pose.bones
        origin = np.mean([pb["thigh_fk." + a].bone.head_local[:] for a in "LR"], 0)
        goals = {}
        shoulders = {}
        arms = {}
        cases[k] = (r, root, pelvis, chest, head, shoulders, goals, arms)
        for j, a in enumerate("LR"):
            sign = 1 - 2 * j
            heading = data.get(k + "heading")
            yaw = heading[i, j] if heading is not None else 90 * side + sign * 9
            front = (
                (R("Z", yaw) @ np.array([0.0, -1.0, 0.0]) - pelvis[:, 1]) * 0.5
                if heading is not None
                else np.array([side, -0.23 * sign * side, 0.0])
            )
            goals[a, "leg"] = (
                feet[j],
                feet[j] + front * 0.55,
                R("Z", yaw) @ R("X", -14 * air[j]),
            )
            pts = np.array(
                [
                    pb[x + "_fk." + a].bone.head_local[:]
                    for x in ["upper_arm", "forearm", "hand"]
                ]
            )
            reach = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() - 0.006
            h = hands[j]
            shoulders[a] = (
                chest
                @ R("Z", sign * min(0, h[1] + 0.12) * 31)
                @ R("Y", -sign * max(0, h[2] + 0.18) * 28)
            )
            clav = np.array(pb["shoulder." + a].bone.head_local)
            start = root + chest @ (clav - origin) + shoulders[a] @ (pts[0] - clav)
            target = start + chest @ (h - [pts[0, 0], 0, 0])
            arms[a] = [pts, start, target, reach]

    for k, (r, root, pelvis, chest, head, shoulders, goals, arms) in cases.items():
        for a, (pts, start, target, reach) in arms.items():
            sign = 1 if a == "L" else -1
            pole = chest @ np.array([0.56 * sign, 0.78, -0.84])
            mid, end, *_ = hinge(pts, start, target, pole, rest_pole=[sign, 0.6, 0])
            Q = aim(chest @ (pts[2] - pts[1]), end - mid) @ chest
            goals[a, "arm"] = end, mid, Q
        bake_targets(r, f, past[k], root, pelvis, chest, head, shoulders, goals)
