"""Deform native guide families with a shared volume, preserving attached roots."""

import json
import itertools
import numpy as np


def interpolate(grid, coords):
    shape = np.array(grid.shape[:3])
    valid = ((coords >= 0) & (coords < shape - 1)).all(-1)
    low = np.clip(np.floor(coords).astype("i"), 0, shape - 2)
    t = np.clip(coords - low, 0, 1)
    value = np.zeros((*coords.shape[:-1], grid.shape[-1]), "f")
    for signs in itertools.product([0, 1], repeat=3):
        idx = low + signs
        value += (
            grid[tuple(np.moveaxis(idx, -1, 0))]
            * np.where(signs, t, 1 - t).prod(-1)[..., None]
        )
    return value * valid[..., None]


def comb(x, field, origin, pitch):
    # Filter direction changes along arc length. Do not impose a direction sign
    # or translate roots, even when a camera crops the bottom of the hairstyle.
    n = x.shape[1]
    ids = np.unique(np.r_[np.arange(0, n, 3), n - 1])
    samples = interpolate(field, (x[:, ids] * 100 - origin) / pitch)
    s = np.arange(n)
    left = np.clip(np.searchsorted(ids, s, side="right") - 1, 0, len(ids) - 2)
    w = ((s - ids[left]) / (ids[left + 1] - ids[left]))[None, :, None]
    data = (1 - w) * samples[:, left] + w * samples[:, left + 1]
    v = np.diff(x, axis=1)
    cost = data[:, 1:, 3:].reshape(*v.shape[:-1], 3, 3)
    dv = -np.einsum("...ij,...j->...i", cost, v)
    dv -= (
        v
        * (dv * v).sum(-1, keepdims=True)
        / np.maximum(1.0e-12, (v * v).sum(-1, keepdims=True))
    )
    bend = np.zeros_like(x)
    bend[:, 1:] = np.cumsum(0.46 * dv, axis=1)
    delta = 0.0065 * data[:, :, :3] + bend / (
        1 + np.linalg.norm(bend, axis=-1, keepdims=True) / 0.048
    )
    for _ in range(3):
        delta[:, 1:-1] = (
            0.25 * delta[:, :-2] + 0.5 * delta[:, 1:-1] + 0.25 * delta[:, 2:]
        )
    u = np.minimum(1.0, np.linspace(0.0, 1.0, n) / 0.19)
    return x + delta * (u * u * (3 - 2 * u))[None, :, None]


def comb_short(x, front, camera):
    root = x[:, 0, :]
    h, w = front.shape[:2]
    xy = np.rint((root * 100) @ camera[:, :3].T + camera[:, 3]).astype(int)
    valid = ((xy >= 0) & (xy < [w, h])).all(1)
    tx, ty, c = front[xy[:, 1].clip(0, h - 1), xy[:, 0].clip(0, w - 1)].T
    B = camera[:, :3] / np.linalg.norm(camera[0, :3])
    displacement = x - root[:, None, :]
    a, b = (displacement[:, -1] @ B.T).T
    angle = np.arctan2(a * ty - b * tx, a * tx + b * ty)
    theta = (
        0.45 * np.clip((angle + np.pi / 2) % np.pi - np.pi / 2, -0.72, 0.72) * c * valid
    )
    co, si = np.cos(theta)[:, None] - 1, np.sin(theta)[:, None]
    a, b = (displacement @ B.T).transpose(2, 0, 1)
    return x + np.stack((co * a - si * b, si * a + co * b), axis=2) @ B


def apply(d, head):
    import bpy

    with np.load(d / "volume.npz") as z:
        field, origin, pitch, front, camera = [
            z[k] for k in ("field", "origin", "pitch", "front", "camera")
        ]
        report = {"supported_voxels": int(z["active"]), "groups": {}}
    for ob in bpy.context.scene.objects:
        if ob.type != "CURVES" or ob.parent != head:
            continue
        h = ob.data
        count = len(h.curves)
        if count == 0:
            continue
        pos = h.attributes["position"].data
        x = np.empty((count, len(pos) // count, 3), "f")
        pos.foreach_get("vector", x.ravel())
        roots = x[:, 0].copy()
        short = ob.name.startswith(("Brow", "Lip", "Beard"))
        moved = []
        for i in range(0, count, 1024):
            q = x[i : i + 1024]
            result = (
                comb_short(q, front, camera) if short else comb(q, field, origin, pitch)
            )
            moved.extend(np.linalg.norm(q - result, axis=2).max(1) * 100)
            q[:] = result
        if not np.isfinite(x).all() or not np.array_equal(x[:, 0], roots):
            raise ValueError("Lost hair attachment")
        pos.foreach_set("vector", x.ravel())
        if ob.name.startswith("Brow"):
            radius = h.attributes["radius"].data
            r = np.empty(len(radius), "f")
            radius.foreach_get("value", r)
            radius.foreach_set("value", r * 0.81)
        h.update_tag()
        report["groups"][ob.name] = dict(
            strands=count,
            moved=int(np.count_nonzero(np.array(moved) > 0.01)),
            max_mm=float(max(moved)),
        )
    (d / "groom-field.json").write_text(json.dumps(report, indent=2), encoding="utf8")
