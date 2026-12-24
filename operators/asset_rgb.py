"""Ordered orthographic RGB turntables. Coordinates normalized to image width."""

import numpy as np
import cv2 as cv
from scipy import sparse
from .reference_volume import View, normals, guarded_detail
from .reference_shape import zbuffer, visibility
from .asset_reference import unwrap
from .surface_finish import fair


def foreground(rgb):
    a = np.asarray(rgb, np.float32)
    bg = np.median(np.concatenate((a[0], a[-1], a[:, 0], a[:, -1])), axis=0)
    flat = (np.max(abs(a - bg), axis=2) < 0.04).astype("uint8")
    # Tiny enclosed near-background regions in specular surfaces cut false tunnels.
    _, idx, stats, _ = cv.connectedComponentsWithStats(flat)
    speck = stats[:, cv.CC_STAT_AREA] < max(16, flat.size * 0.0005)
    flat[speck[idx]] = 0
    return cv.morphologyEx(1 - flat, cv.MORPH_CLOSE, np.ones((3, 3), "uint8")).astype(
        bool
    )


def turntable(images, *, poles=True, span=1.0):
    count = len(images) - 2 * int(poles)
    if count < 6 or not span > 0:
        raise ValueError("expected at least six evenly spaced views")
    h, w, c = images[0].shape
    views = []
    for i, a in enumerate(images):
        if a.shape != (h, w, 3) or a.dtype != np.uint8:
            raise ValueError("expected matched uint8 RGB")
        t = i * 2 * np.pi / count
        frame = (
            [[np.cos(t), np.sin(t), 0], [0, 0, -1]]
            if i < count
            else [[1, 0, 0], [0, -1 if i == count else 1, 0]]
        )
        views.append(
            View(
                foreground(a / 255.0),
                np.c_[np.asarray(frame) * w / span, [(w - 1) / 2, (h - 1) / 2]],
            )
        )
    return views


def carrier(views, *, resolution=136, faces=30000, size=1024):
    span = views[0].mask.shape[1] / views[0].scale[0]
    hi = np.full(3, 0.496 * span)
    p, f = robust_hull(views, hi, resolution)
    p = fair(p, f, passes=5)
    q, g, uv = unwrap(p, f, faces=faces, size=size)
    return q, g, uv


def stereo_offsets(p, f, views, images, count, *, limit):
    """Rectified ortho sweep around the visible hull, testing both adjacent frames."""
    n = normals(p, f)
    shift = np.zeros(len(p))
    support = np.zeros(len(p))
    maps = []
    for im in images[:count]:
        gray = cv.cvtColor(im, cv.COLOR_RGB2GRAY).astype("f") / 255
        local = gray - cv.GaussianBlur(gray, (0, 0), 3)
        maps.append(np.dstack((gray, local)))
    angle = 2 * np.pi / count
    for i, v in enumerate(views[:count]):
        buf = zbuffer(p, f, v)
        ok = np.isfinite(buf) & v.mask
        z = np.where(ok, buf, 0).astype("f")
        y, x = np.indices(z.shape, dtype="f")
        cx = v.camera[0, 3]
        u = (x - cx) * np.cos(angle) + cx
        loss = []
        offsets = np.linspace(-limit, limit * 0.16, 17)
        for dz in offsets:
            errors = []
            for direction in (-1, 1):
                col = (u - direction * np.sin(angle) * (z + dz) * v.scale[0]).astype(
                    "f"
                )
                other = cv.remap(maps[(i + direction) % count], col, y, cv.INTER_LINEAR)
                err = abs(other - maps[i])
                errors.append(
                    cv.boxFilter(
                        np.minimum(err[:, :, 0], 0.13)
                        + 2 * np.minimum(err[:, :, 1], 0.09),
                        -1,
                        (7, 7),
                    )
                )
            loss.append(errors[0] + errors[1] + 0.042 * (dz / limit) ** 2)
        loss = np.stack(loss)
        best = loss.argmin(0)
        gain = loss[np.argmin(abs(offsets))] - loss.min(0)
        conf = ok * np.clip(gain / 0.055, 0, 1) * np.clip(1 - loss.min(0) / 0.31, 0, 1)
        incidence = n @ v.axis
        w = visibility(p, n, v, buf, tolerance=limit * 0.3) * np.maximum(incidence, 0)
        shift += w * v.sample(conf * offsets[best], p)
        support += w * v.sample(conf, p)
    return shift / np.maximum(support, 1e-8), np.clip(support, 0, 1)


def regions(p, f, views, images, count):
    """Cluster co-visible surface colors, position and orientation on the face graph."""

    n = normals(p, f)
    total = np.zeros_like(p)
    weights = np.zeros(len(p))
    for v, a in zip(views, images):
        w = visibility(p, n, v, zbuffer(p, f, v), tolerance=3 / v.scale[0]) ** 2
        total += v.sample(a.astype("f") / 255, p) * w[:, None]
        weights += w
    colors = total / np.maximum(weights[:, None], 1e-6)
    feat = np.column_stack((p / np.ptp(p, 0).max() * 1.9, n * 0.24, colors * 1.4))[
        f
    ].mean(1)
    rows = np.repeat(np.arange(len(f)), 3)
    incidence = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, f.ravel())), shape=(len(f), len(p))
    )
    graph = incidence @ incidence.T
    graph.data = (graph.data == 2).astype(float)
    graph.eliminate_zeros()
    if not 1 <= count <= len(f):
        raise ValueError("invalid region count")
    i, j = graph.nonzero()
    graph.data[:] = 0.01 + np.linalg.norm(feat[i] - feat[j], axis=1)
    return partition(graph, feat, count)


def partition(graph, feat, count):
    from scipy.sparse.csgraph import connected_components, dijkstra

    _, component = connected_components(graph)
    size = np.bincount(component)[component]
    active = size >= min(size.max(), max(2, len(feat) / (count * 4)))
    dist = np.full(len(feat), np.inf)
    labels = np.full(len(feat), -1)
    for k in range(count):
        priority = np.where(active, dist, -1)
        if priority.max() <= 0:
            break
        cost = dijkstra(graph, indices=priority.argmax())
        labels[cost < dist] = k
        dist = np.minimum(dist, cost)
    if np.any(labels < 0):
        from scipy.spatial import cKDTree

        known = labels >= 0
        labels[~known] = labels[known][cKDTree(feat[known]).query(feat[~known])[1]]
    return labels


def assemble(p, f, labels, delta, weight, limit):
    """Each region solves separately. Shared boundary vertices are welded to the common rest pose."""
    out = p.copy()
    lo = np.full(len(p), len(f))
    hi = np.full(len(p), -1)
    np.minimum.at(lo, f.ravel(), labels.repeat(3))
    np.maximum.at(hi, f.ravel(), labels.repeat(3))
    reports = []
    for k in np.unique(labels):
        ids, rev = np.unique(f[labels == k], return_inverse=True)
        free = lo[ids] == hi[ids]
        local = rev.reshape(-1, 3)
        if not free.any():
            continue
        q, r = guarded_detail(
            p[ids], local, delta[ids], weight[ids], smoothing=3, limit=limit
        )
        out[ids[free]] = q[free]
        reports.append(dict(part=int(k), vertices=len(ids), **r))
    from .surface_edit.graph_fit import local_guard

    return local_guard(p, f, p, out)[0], reports


def shading(p, f, uv, views, images, *, size=1024):
    """Fit low-order illumination and estimate surface response from view variance."""
    from .reference_bake import bake
    from .reference_fields import bands
    from .surface_edit.triangle_feedback import raster
    from .asset_adaptive import lighting

    n = normals(p, f)
    obs = []
    for v, a in zip(views, images, strict=True):
        xy, i, b = raster(p, f, np.vstack([v.camera, [0, 0, 0, 1]]), v.mask.shape)
        x, y = xy.T
        world = np.zeros(a.shape, "f")
        world[y, x] = np.einsum("ij,ijk->ik", b, n[f[i]])
        facing = np.clip(world @ v.axis, 0, 1)
        _, _, fine, _, trust = bands(a, v.mask, 6)
        trust *= facing**3
        color, _ = lighting(a.astype("f") / 255, world, trust)
        hot = np.clip((color.min(2) - 0.74) * 4, 0, 1)
        trust *= 1 - 0.92 * hot
        obs.append((v, np.dstack((color, color**2, fine, trust)).astype("f"), 1))
    atlas, confidence, stats = bake(
        p,
        f,
        uv,
        obs,
        size=size,
        tolerance=4 / views[0].scale[0],
        defaults=(0.15, 0.15, 0.15, 0.0225, 0.0225, 0.0225, 0),
    )
    mean = atlas[:, :, :3]
    variation = np.sqrt(np.maximum(0, atlas[:, :, 3:6] - mean**2).mean(2))
    var = cv.GaussianBlur(variation, (0, 0), 2)
    base = np.clip(mean - 0.32 * var[..., None] + atlas[:, :, 6, None] * 0.24, 0, 1)
    rough = np.clip(0.5 - 1.7 * var, 0.16, 0.55)
    metal = np.clip(0.15 + 2.9 * var, 0.12, 0.8)
    return dict(
        base=base,
        rough=rough,
        metal=metal,
        height=np.clip(0.5 + 0.45 * atlas[:, :, 6], 0, 1),
        coverage=confidence,
    ), stats


def robust_hull(views, hi, resolution):
    """A single enclosed background-colored spot must not cut through the shell."""
    from scipy.ndimage import binary_fill_holes
    from .space import surface

    outer = [View(binary_fill_holes(v.mask), v.camera) for v in views]

    def field(p):
        boundary, first, second = [np.full(p.shape[:-1], -np.inf) for _ in range(3)]
        for v, filled in zip(views, outer):
            boundary = np.maximum(boundary, filled.field(p))
            value = v.field(p)
            second = np.maximum(second, np.minimum(first, value))
            first = np.maximum(first, value)
        return np.maximum(boundary, second)

    return surface(field, -hi, hi, resolution)


def segment(rgb, prior):
    """GrabCut from an agent's trimap. Values 0/1 hard, 2/3 probable background/foreground."""
    labels = np.asarray(prior)
    if (
        labels.shape != rgb.shape[:2]
        or not np.isin(labels, [0, 1, 2, 3]).all()
        or len(np.unique(labels % 2)) != 2
    ):
        raise ValueError("invalid trimap")
    result = labels.astype("uint8")
    cv.grabCut(
        np.ascontiguousarray(rgb), result, None, None, None, 4, cv.GC_INIT_WITH_MASK
    )
    return (result % 2).astype(bool)


def build(
    images,
    *,
    span=1.0,
    poles=True,
    parts=None,
    patches=16,
    resolution=144,
    faces=32000,
    size=1024,
    limit=None,
):
    """Named complete silhouettes per view or automatic surface partitioning.
    All components retain the shared turntable origin and scale."""
    views = turntable(images, poles=poles, span=span)
    if limit is None:
        limit = 0.046 * span
    if not 0 < limit < span or not 24 <= resolution <= 320 or patches < 1:
        raise ValueError("invalid limits")
    result = {}
    for name, masks in (parts or {"surface": None}).items():
        local = views
        if masks is not None:
            local = [View(mask, v.camera) for v, mask in zip(views, masks, strict=True)]
            if any(v.mask.shape != im.shape[:2] for v, im in zip(local, images)):
                raise ValueError("misaligned part masks")
        p, f, uv = carrier(local, resolution=resolution, faces=faces, size=size)
        delta, w = stereo_offsets(
            p, f, local, images, len(images) - 2 * int(poles), limit=limit
        )
        labels = (
            regions(p, f, local, images, patches)
            if masks is None
            else np.zeros(len(f), int)
        )
        q, log = assemble(p, f, labels, delta, w, limit * 0.72)
        maps, stats = shading(q, f, uv, local, images, size=size)
        result[name] = dict(
            positions=q,
            faces=f,
            uv=uv,
            labels=labels,
            maps=maps,
            coverage=stats,
            log=log,
            normals=normals(q, f),
        )
    return result
