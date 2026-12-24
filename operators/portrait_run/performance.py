"""Expression and camera from visible facial intervals, preserving fitted identity."""

import numpy as np
from pathlib import Path


def observe(directory, image):
    import sys
    import json
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from .solve import camera

    directory = Path(directory)
    cfg = json.loads((directory / "input.json").read_text(encoding="utf8"))
    sys.path.insert(0, cfg["lab"])
    import fit

    target, scores = fit.detect(Path(image))
    target = target * [1.0, -1.0]
    p = np.load(directory / "mesh.npz")["vertices"]
    data = np.load(directory / "controls.npz")
    keys = ("Smile", "UpperLip", "Blink_L", "Blink_R")
    offsets = np.stack([data[k] for k in keys])
    jaw = data["joints"][2]
    weights = data["weights"][:, 2, None]

    def project(x):
        skin = p + np.einsum("n,nij->ij", x[:4], offsets)
        rot = Rotation.from_rotvec([np.deg2rad(x[4]), 0, 0]).as_matrix()
        posed = skin + weights * ((skin - jaw) @ (rot - np.eye(3)).T)
        return fit.sample(posed)

    def pair(key):
        return np.array([scores[key + side] for side in ("Left", "Right")])

    smile = pair("mouthSmile").mean()
    blink = pair("eyeBlink")
    squint = pair("eyeSquint")
    aperture = np.linalg.norm(target[13] - target[14]) / np.linalg.norm(
        target[61] - target[291]
    )
    prior = np.clip(
        [
            smile,
            max(pair("mouthUpperUp").mean(), 0.48 * smile),
            *np.clip(blink + 0.39 * squint, 0, 1),
            max(26 * scores["jawOpen"], 30 * aperture),
        ],
        0,
        [1, 1, 1, 1, 22],
    )

    def features(t):
        def interval(i, j):
            return np.linalg.norm(t[i] - t[j])

        width = interval(61, 291)
        return np.array(
            [
                width / interval(33, 263),
                interval(13, 14) / width,
                (interval(82, 87) + interval(312, 317)) / (2 * width),
                interval(386, 374) / interval(362, 263),
                interval(159, 145) / interval(33, 133),
                (t[13, 1] + t[14, 1] - t[61, 1] - t[291, 1]) * 0.5 / width,
            ]
        )

    goal = features(target)
    expr = prior
    for _ in range(2):
        M = camera(project(expr), target, False)

        def residual(x):
            feat = features(project(x) @ M[:, :3].T + M[:, 3])
            return np.r_[
                (feat - goal) / [0.048, 0.024, 0.041, 0.049, 0.049, 0.051],
                (x - prior) / [0.19, 0.17, 0.13, 0.13, 2.4],
            ]

        expr = least_squares(
            residual, expr, bounds=(0, [1.0, 1.0, 1.0, 1.0, 24.0]), loss="soft_l1"
        ).x
    axes = M[:, :3] / np.linalg.norm(M[0, :3]) * np.array([[1], [-1]])
    rot = np.vstack((axes, np.cross(*axes)))
    return dict(
        source=Path(image).name,
        shape=dict(zip(keys, expr[:4].tolist())),
        jaw_degrees=float(expr[-1]),
        view=rot.tolist(),
        measured=goal.tolist(),
        fitted=features(project(expr) @ M[:, :3].T + M[:, 3]).tolist(),
    )


def apply(rig, face, performance):
    from math import radians
    import bpy

    for name, v in performance["shape"].items():
        face.data.shape_keys.key_blocks[name].value = v
    jaw = rig.pose.bones["Jaw"]
    jaw.rotation_mode = "XYZ"
    jaw.rotation_euler.x = radians(performance["jaw_degrees"])
    bpy.context.view_layer.update()


def frame(rig, cam, performance, *, height_ipd=5.25):
    """Align the lens to the observation. The actor, groom and stage remain still."""
    from mathutils import Vector, Matrix
    import bpy

    a, b = [rig.data.bones["Eye." + side].head_local for side in "LR"]
    center = (a + b) * 0.5
    unit = (a - b).length
    basis = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
    view = (
        rig.matrix_world.to_quaternion().to_matrix()
        @ basis
        @ Matrix(performance["view"]).transposed()
    )
    h = unit * rig.matrix_world.to_scale().x * height_ipd
    focus = rig.matrix_world @ (center + Vector((0, -unit * 0.23, -unit * 0.29)))
    mat = view.to_4x4()
    mat.translation = focus + view.col[2] * (h * cam.data.lens / cam.data.sensor_height)
    cam.matrix_world = mat
    bpy.context.view_layer.update()
