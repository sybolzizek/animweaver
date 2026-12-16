"""Reference silhouettes and undirected tangent evidence in a common local frame."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from operators.surface_edit.fiber_field import fiber_field
from operators.surface_edit.residual_router import image_bands


def measurements(rgb, labels):
    from scipy.ndimage import distance_transform_edt

    gray = rgb.astype(float) @ [0.2126, 0.7152, 0.0722]
    region = labels.argmax(2)
    inside = np.isin(region, [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
    if not inside.any() or inside.all():
        raise ValueError("No head contour")
    sdf = gaussian_filter(
        distance_transform_edt(inside) - distance_transform_edt(~inside), 2.0
    )
    flow = fiber_field(gray, scale=0.95, window=2.55)
    angle = 0.5 * np.arctan2(flow[:, :, 1], flow[:, :, 0])
    coherence = flow[:, :, 2] * np.clip(flow[:, :, 3] / 2.4, 0, 1)
    grayband = image_bands(gray)
    skin = np.isin(region, [1, 2, 11, 12])
    strength = np.median(np.abs(grayband["texture"][skin])) if skin.any() else 0
    return np.dstack(
        [
            sdf,
            *np.gradient(sdf)[::-1],
            np.cos(angle),
            np.sin(angle),
            coherence,
            labels[:, :, 13],
            skin,
        ]
    ), float(strength)


def volume(fields, cams, points):
    # A projected hair tangent t contributes the world plane (perp(t) @ camera).
    # Sum its outer product so opposite signs cannot cancel each other.
    tensor = np.zeros((len(points), 3, 3))
    mass = np.zeros(len(points))
    dist = np.full(len(points), np.inf)
    push = np.zeros_like(points, dtype=float)
    views = np.zeros(len(points), int)
    for image, M in zip(fields, cams):
        xy = points @ M[:, :3].T + M[:, 3]
        h, w = image.shape[:2]
        valid = ((xy >= 2) & (xy < [w - 2, h - 2])).all(1)
        sdf, dx, dy, tx, ty, coh, hair, _ = [
            map_coordinates(f, xy[:, ::-1].T, order=1, mode="nearest")
            for f in image.transpose(2, 0, 1)
        ]
        scale = np.linalg.norm(M[0, :3])
        B = M[:, :3] / scale
        sdf /= scale
        update = valid & (sdf < dist)
        dist[update] = sdf[update]
        push[update] = np.stack([dx[update], dy[update]], 1) @ B
        n = np.stack([-ty, tx], 1) @ B
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-7)
        weight = valid * coh * hair
        tensor += np.einsum("ni,nj,n->nij", n, n, weight)
        mass += weight
        views += valid
    active = (views >= 2) & (mass > 0.15)
    dist[~np.isfinite(dist)] = 100.0
    push *= np.where(active, np.clip(1.8 - dist, 0.0, 13.0), 0)[:, None]
    tensor /= np.maximum(1.0, mass[:, None, None])
    return push, tensor, active


def prepare(d, detected, parsed, cams):
    fields, strength = zip(
        *(measurements(pair[0], seg) for pair, seg in zip(detected, parsed))
    )
    # Local coordinates are in millimetres, with Blender axis ordering.
    M = np.asarray(cams).copy()
    M[:, :, :3] = M[:, :, :3][:, :, [0, 2, 1]] * [1, -1, 1]
    origin = np.array([-125.0, -100.0, -140.0])
    pitch = 4.0
    shape = (64, 80, 81)
    grid = np.indices(shape).reshape(3, -1).T * pitch + origin
    push, tensor, active = volume(fields, M, grid)
    field = np.c_[push, tensor.reshape(-1, 9)].reshape(*shape, 12)
    field = gaussian_filter(field, (0.8, 0.8, 0.8, 0))
    np.savez(
        d / "volume.npz",
        field=field.astype("f"),
        origin=origin,
        pitch=pitch,
        front=fields[0][:, :, 3:6].astype("f"),
        camera=M[0],
        active=active.sum(),
        texture=np.mean(strength[:2]),
    )
    # A sheet width not divisible by three produces differently sized views.
    arrays = {}
    for key, values in (
        ("rgb", [q[0] for q in detected]),
        ("skin", [q[:, :, -1].astype("u1") for q in fields]),
    ):
        if len({a.shape for a in values}) == 1:
            arrays[key] = np.stack(values)
        else:
            arrays.update({f"{key}_{i}": a for i, a in enumerate(values)})
    np.savez(d / "views.npz", cams=cams, **arrays)
