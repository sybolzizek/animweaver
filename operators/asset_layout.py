"""Part-first inverse construction from semantic RGB windows in calibrated views."""

import numpy as np
import cv2 as cv
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation
from .asset_inverse import triangulate
from .asset_whole import register
from .freeform import loft


def pair_windows(left, right):
    """Associate unlabeled profile detections by class and common scanline."""
    if len(left) != len(right):
        raise ValueError("supply only shared observations")
    if not left:
        return {}

    def row(w):
        return np.asarray(w[1])[1::2]

    cost = np.array(
        [
            [np.linalg.norm(row(x) - row(y)) if x[0] == y[0] else np.inf for y in right]
            for x in left
        ]
    )
    i, j = linear_sum_assignment(cost)
    return dict(zip(i.tolist(), j.tolist()))


def measure(image, box, channel):
    x, y, r, b = map(int, box)
    im = image[y:b, x:r]
    if not im.size or x < 0 or y < 0 or im.shape[:2] != (b - y, r - x):
        raise ValueError("invalid observation")
    h, s, v = cv.split(cv.cvtColor(im, cv.COLOR_RGB2HSV))
    bg = np.median(image[0], axis=0)
    fg = np.max(abs(im.astype(float) - bg), axis=2) > 6
    ok = (
        fg
        & {
            "warm": (s > 60) & (h < 38),
            "dark": v < 117,
            "neutral": (s < 58) & (v > 120),
            "all": fg,
        }[channel]
    )
    iy, ix = np.where(ok)
    if len(ix) < 6:
        return np.array(box, float), 0.0
    bounds = np.r_[np.percentile(ix, [1, 99]) + x, np.percentile(iy, [1, 99]) + y][
        [0, 2, 1, 3]
    ]
    # Limit shrinkage on occluded sides.
    win = np.array(box, float)
    lim = np.tile((win[2:] - win[:2]) * 0.1, 2)
    bounds = win + np.clip(bounds - win, -lim, lim)
    slope = 0.0
    if np.ptp(ix) > 10:
        u = np.unique(ix)
        med = np.array([np.median(iy[ix == k]) for k in u])
        slope = least_squares(
            lambda p: p[0] * u + p[1] - med, [0, np.median(med)], loss="soft_l1"
        ).x[0]
    return bounds, float(slope)


def locate(views, boxes):
    cams = [v.camera[:, :3] for v in views]
    cen = triangulate(views, [(w[:2] + w[2:]) / 2 for w in boxes])
    a = abs(np.vstack(cams))
    if np.linalg.matrix_rank(a) < 3:
        raise ValueError("need independent extents")
    size = least_squares(
        lambda x: a @ x - np.concatenate([w[2:] - w[:2] for w in boxes]),
        np.ones(3),
        bounds=(1.0e-6, np.inf),
        loss="soft_l1",
    ).x
    return cen, size


def sections(view, box, *, error=1.8):
    """Fit a faceted meridian to a visible silhouette in its image window."""
    x, y, r, b = map(int, box)
    rows = []
    for j, line in enumerate(view.mask[y:b, x:r]):
        ids = np.flatnonzero(line)
        if len(ids) > 1:
            rows.append([j, np.ptp(ids)])
    if len(rows) < 3:
        raise ValueError("no section evidence")
    pts = cv.approxPolyDP(np.float32(rows), error, False).reshape(-1, 2)
    return np.c_[
        0.5 - pts[::-1, 0] / rows[-1][0],
        np.maximum(0.015, pts[::-1, 1] / max(i[1] for i in rows)),
    ]


def construct(spec, center, size, frame, profile=None):
    n = spec.get("sides", 12)
    if n < 3:
        raise ValueError("invalid sides")
    a = (np.arange(n) + 0.5) * 2 * np.pi / n
    ring = np.c_[np.cos(a), np.sin(a)]
    ring /= np.max(abs(ring), axis=0)
    if profile is None:
        bevel = spec.get("taper", 0)
        profile = (
            [[-0.5, 1], [0.5, 1]]
            if not bevel
            else [
                [-0.5, 1 - bevel],
                [-0.5 + bevel, 1],
                [0.5 - bevel, 1],
                [0.5, 1 - bevel],
            ]
        )
    if spec.get("shape") == "orb":
        lat = np.linspace(-1.53, 1.53, n // 2 + 1)
        profile = np.c_[0.5 * np.sin(lat), np.cos(lat)]
    p, f = loft([np.c_[ring * w * 0.5, np.full(n, z)] for z, w in profile], cap=True)
    return (p * size) @ frame.T + center, f


def layout(specs, views, images, *, radius=4):
    """World XYZ from front and orthogonal side regions. No reference geometry."""
    obs = {}
    for k, s in specs.items():
        ids = list(map(int, s["windows"]))
        boxes = []
        slopes = []
        for i, w in zip(ids, s["windows"].values()):
            box, m = measure(images[i], w, s.get("channel", "all"))
            boxes.append(box)
            slopes.append(m)
        c, d = locate([views[i] for i in ids], boxes)
        obs[k] = (c, d, np.array(slopes))
    parts = {}
    faces = {}
    groups = {}
    for k, s in specs.items():
        c, d, _ = obs[k]
        rot = np.eye(3)
        if "wrap" in s:
            center, extent, _ = obs[s["wrap"]]
            c = c.copy()
            c[:2] = center[:2]
            d = d.copy()
            d[:2] = np.maximum(d[:2], extent[:2] * 1.026)
        if "tilt" in s:
            ref = s["tilt"]
            rows = [views[int(i)].camera[0, :3] for i in specs[ref]["windows"]]
            axes = np.asarray(rows)[:, :2]
            axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
            u, v = np.linalg.lstsq(axes, obs[ref][2], rcond=None)[0]
            rot = Rotation.from_rotvec([-v, u, 0]).as_matrix()
        if "axis" in s:
            start, end = [obs[j][0] for j in s["axis"]]
            z = end - start
            length = np.linalg.norm(z)
            if length < 1e-6:
                raise ValueError("empty axis")
            z = z / length
            rot = Rotation.align_vectors([z], [[0.0, 0.0, 1.0]])[0].as_matrix()
            if s.get("bridge"):
                c = (start + end) / 2
                widths = (d - abs(end - start)) / np.maximum(np.sqrt(1 - z * z), 0.1)
                width = np.median(widths[:2].clip(0.55 * d.min(), d.min()))
                d = np.array([width, width, length])
            else:
                d = np.array([d.max(), d.max(), d.min() * 0.24])
        if s.get("thin"):
            d = d.copy()
            d[2] = max(d[2] - (abs(rot[2, :2]) * d[:2]).mean(), d[2] * 0.52)
        profile = None
        if "meridian" in s:
            index = int(s["meridian"])
            profile = sections(views[index], s["windows"][str(index)])
        parts[k], faces[k] = construct(s, c, d, rot, profile)
        groups[k] = s.get("group", k)
        if "studs" in s:
            count = s["studs"]
            for j in range(count):
                theta = j * 2 * np.pi / count
                name = f"{k}.{j}"
                normal = np.array([np.sin(theta), -np.cos(theta), 0])
                pos = c + rot @ (normal * d * 0.5)
                parts[name], faces[name] = construct(
                    {"shape": "orb", "sides": 8}, pos, np.full(3, d[2] * 0.39), rot
                )
                groups[name] = groups[k]
    # Dense samples along mesh edges improve depth tests for sparse faceted assets.
    clouds = {}
    for k, p in parts.items():
        e = np.unique(
            np.sort(np.vstack([np.c_[f, np.roll(f, 1)] for f in faces[k]]), axis=1),
            axis=0,
        )
        clouds[k] = np.vstack(
            [p[e[:, 0]] * t + p[e[:, 1]] * (1 - t) for t in np.linspace(0, 1, 9)]
        )
    matrices, report = register(clouds, views, images, groups=groups, radius=radius)
    report["groups"] = groups
    report["matrices"] = {k: v.tolist() for k, v in matrices.items()}
    for k, p in parts.items():
        m = matrices[groups[k]]
        parts[k] = p @ m[:3, :3].T + m[:3, 3]
    return parts, faces, report
