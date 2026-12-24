"""Reference pass on an existing FLAME cage. Keep the rig's optical attachments."""

import numpy as np
from scipy.spatial import cKDTree
from . import solve, surface_pass, semantic_support, render_constraints
from .eye_pass import CURVES
from operators.surface_edit.graph_fit import local_guard
from operators.surface_edit.quality import inspect_surface


def refit(p, faces, ids, bary, images, landmarks, *, secondary=0.35, skin_count=3931):
    """Front observation first, optional oblique. Millimetres, y up, z forward.
    Fade out around optical rims. Return lid targets separately for native controls.
    """
    if not 1 <= len(images) == len(landmarks) <= 2:
        raise ValueError("expected front and optional oblique landmarks")
    labels = surface_pass.parse_views(images)
    raw = [a[:, :2].copy() for a in landmarks]
    obs, weights, _ = zip(*(semantic_support.fuse(a, b) for a, b in zip(raw, labels)))
    weights = [w * (secondary if i else 1) for i, w in enumerate(weights)]
    q, cams, history = solve.refine(
        p, faces, ids, bary, obs, skin_count, confidence=weights, coherent=True
    )
    fs = faces[faces.max(1) < skin_count]
    skin = slice(0, skin_count)
    detail, report = surface_pass.detail(
        q[skin].copy(),
        fs,
        list(cams),
        images,
        obs,
        ids,
        bary,
        None,
        parsed=labels,
        confidence=weights,
    )
    q[skin], _ = local_guard(
        p[skin],
        fs,
        q[skin],
        detail,
        area=0.2,
        stretch=(0.35, 2.5),
        min_normal_dot=0.12,
        repair_steps=2,
        projected_area=False,
    )
    q, _, spans = render_constraints.preserve(
        q, p, fs, ids, bary, cams, raw, obs, weights, None
    )
    rim = np.unique([i for top, bottom, _ in CURVES.values() for i in top + bottom])
    pts = (p[ids[rim]] * bary[rim, :, None]).sum(1)
    u = np.clip((cKDTree(pts).query(p[skin])[0] - 4) / 13, 0, 1)
    q[skin] = p[skin] + (q[skin] - p[skin]) * (u * u * (3 - 2 * u))[:, None]
    q[skin], _ = local_guard(
        p[skin],
        fs,
        p[skin],
        q[skin],
        area=0.2,
        stretch=(0.35, 2.5),
        min_normal_dot=0.12,
        repair_steps=2,
        projected_area=False,
    )
    inspect_surface(p[skin], q[skin], fs, min_normal_dot=0.12)
    cam = solve.camera((q[ids] * bary[..., None]).sum(1), obs[0], False, weights[0])
    return q, cam, labels[0], obs[0], dict(sparse=history, dense=report, spans=spans)
