"""Inverse construction from registered ortho views and a colored end landmark."""

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def triangulate(views, pixels):
    A = np.vstack([v.camera[:, :3] for v in views])
    b = (np.asarray(pixels) - np.array([v.camera[:, 3] for v in views])).ravel()
    x, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        raise ValueError("need parallax")
    return least_squares(lambda u: A @ u - b, x, loss="soft_l1", f_scale=1.5).x


def landmarks(views, images, fit, hue):
    basis = np.asarray(fit["basis"])
    found = {}
    for i, (v, im) in enumerate(zip(views, images, strict=True)):
        if v.axis @ basis[2] < 0.36:
            continue
        hsv = cv.cvtColor(im, cv.COLOR_RGB2HSV)
        mask = cv.inRange(hsv, np.uint8([hue[0], 98, 50]), np.uint8([hue[1], 255, 255]))
        _, _, stat, c = cv.connectedComponentsWithStats(mask)
        prior = v.pixels(fit["origin"])
        r = fit["radius"] * v.scale[0]
        ok = (
            (np.linalg.norm(c - prior, axis=1) < r * 0.95)
            & (stat[:, 4] > 0.06 * r * r)
            & (stat[:, 4] < r * r)
        )
        if ok.any():
            found[i] = c[np.argmax(ok * stat[:, 4])]
    return found


def perimeter(spec, level):
    m = spec["sides"] or 48
    a = np.arange(m) * 2 * np.pi / m + spec["phase"]
    corner = np.c_[np.cos(a), np.sin(a), np.zeros(m)] * spec["radius"]
    u = np.linspace(0, 1, 9, endpoint=False)[None, :, None]
    pts = (
        corner[:, None] * (1 - u) + np.roll(corner, -1, axis=0)[:, None] * u
    ).reshape(-1, 3)
    pts[:, 2] = level * spec["depth"]
    return pts @ spec["basis"] + spec["origin"]


def fit_stack(views, images, body, cap, *, hue, tip=0.43):
    """Joint two-profile fit. Fixed landmark eccentricity in the cap frame."""
    obs = landmarks(views, images, cap, hue)
    if len(obs) < 3:
        raise ValueError("insufficient colored landmark support")
    anchor = triangulate([views[i] for i in obs], list(obs.values()))
    frame = np.array(cap["basis"])
    seed = np.array(cap["origin"])
    scale = cap["radius"]
    eccentric = (anchor - seed) @ frame.T
    eccentric[2] = 0
    active = [i for i, v in enumerate(views) if v.axis @ frame[2] > 0.45]
    dist = []
    for i in active:
        edge = cv.Canny(cv.cvtColor(images[i], cv.COLOR_RGB2GRAY), 32, 84)
        dist.append(cv.distanceTransform(255 - edge, cv.DIST_L2, 5))

    def build(x):
        rot = Rotation.from_rotvec(x[:3]).as_matrix()
        basis = frame @ rot.T
        h = cap["depth"] * x[3]
        center = (
            anchor + x[4:7] * scale - (eccentric * x[7]) @ basis - tip * h * basis[2]
        )
        head = dict(
            cap,
            basis=basis.tolist(),
            origin=center.tolist(),
            radius=scale * x[7],
            depth=h,
        )
        offset = (np.array(body["origin"]) - seed) @ frame.T
        offset[2] = -0.22 * h
        base = dict(
            body,
            basis=basis.tolist(),
            origin=(center + offset @ basis + x[8:11] * scale).tolist(),
            depth=body["depth"] * x[11],
            radius=body["radius"] * x[12],
        )
        return base, head

    init = np.r_[np.zeros(3), 1, np.zeros(3), 1, np.zeros(3), 1, 1]
    bounds = np.r_[[0.48] * 3, 0.42, [0.18] * 3, 0.22, [0.35] * 3, 0.55, 0.25]

    def cost(x):
        base, head = build(x)
        rims = np.vstack(
            [perimeter(base, 0.06), perimeter(base, -1), perimeter(head, 0.25)]
        )
        point = anchor + x[4:7] * scale
        residual = [(x - init) / bounds * 2]
        for i, d in zip(active, dist):
            v = views[i]
            residual.extend(
                [
                    np.minimum(v.sample(d, rims, fill=20), 9) * 0.23,
                    np.maximum(v.field(rims), 0) * v.scale[0] * 0.48,
                ]
            )
        residual.extend([(views[i].pixels(point) - pt) * 1.8 for i, pt in obs.items()])
        return np.concatenate(residual)

    result = least_squares(
        cost,
        init,
        bounds=(init - bounds, init + bounds),
        loss="soft_l1",
        f_scale=2,
        max_nfev=65,
    )
    if not result.success:
        raise RuntimeError(result.message)
    options = {}
    for name, amount in [("fit", 1.0), ("partial", 0.55), ("datum", 0.0)]:
        options[name] = build(init + (result.x - init) * amount)
    return options, dict(
        views=list(obs),
        anchor=anchor.tolist(),
        fit=result.x.tolist(),
        evaluations=result.nfev,
    )


def feedback(views, images, frames, parts, *, border=None):
    from .asset_finish import select_finish

    masks = {}
    for i in next(iter(frames.values())):
        v = views[i]
        field = np.zeros(v.mask.shape, "uint8")
        for spec in parts:
            if np.dot(spec["basis"][2], v.axis) < 0.28:
                continue
            cloud = np.vstack([perimeter(spec, d) for d in (-1, 0.5)])
            cv.fillConvexPoly(
                field, cv.convexHull(np.rint(v.pixels(cloud)).astype("int32")), 1
            )
        masks[i] = {"assembly": cv.dilate(field, np.ones((13, 13), "uint8"))}
        if border is not None:
            masks[i]["assembly"] *= border
    return select_finish({i: images[i] for i in masks}, frames, masks)
