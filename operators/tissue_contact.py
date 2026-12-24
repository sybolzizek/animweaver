"""Neighbour pressure on animated muscle sections, and capped joint volume modes."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def pack(lines, sources):
    """Symmetric positional contact between moving belly samples, relative to rest overlap."""
    names = list(lines)
    path = []
    radius = []
    owner = []
    for k, name in enumerate(names):
        line, curve = lines[name]
        points, radial, track, *_ = sources[name]
        dist, idx = cKDTree(line).query(points)
        widths = np.array(
            [
                np.quantile(dist[idx == j], 0.7) if (idx == j).any() else 0
                for j in range(len(line))
            ]
        )
        widths *= np.sin(np.linspace(0, np.pi, len(line))) ** 0.65
        path.append(curve)
        radius.append(widths[None] * (1 + track[:, None]))
        owner.extend([k] * len(line))
    xyz = np.concatenate(path, axis=1)
    radii = np.concatenate(radius, axis=1)
    owner = np.array(owner)
    pairs = set()
    for x, r in zip(xyz, radii):
        a, b = cKDTree(x).query_pairs(2 * r.max(), output_type="ndarray").T
        near = (owner[a] != owner[b]) & (
            np.linalg.norm(x[a] - x[b], axis=1) < r[a] + r[b]
        )
        pairs.update(zip(a[near], b[near]))
    if not pairs:
        return lines, dict(pairs=0, peak_mm=0.0)
    i, j = np.array(sorted(pairs)).T
    base = np.maximum(
        0, radii[0, i] + radii[0, j] - np.linalg.norm(xyz[0, i] - xyz[0, j], axis=-1)
    )
    delta = np.zeros_like(xyz)
    for _ in range(3):
        v = xyz[:, i] - xyz[:, j] + delta[:, i] - delta[:, j]
        d = np.maximum(1e-9, np.linalg.norm(v, axis=2))
        push = np.maximum(0, radii[:, i] + radii[:, j] - base - d)
        force = 0.5 * v * (push / d)[:, :, None]
        acc = np.zeros_like(xyz)
        count = np.zeros_like(radii)
        for ids, sign in ((i, 1), (j, -1)):
            np.add.at(acc.transpose(1, 0, 2), ids, sign * force.transpose(1, 0, 2))
            np.add.at(count.T, ids, (push > 0).T)
        delta += acc / np.maximum(count, 1)[:, :, None]
        cap = np.minimum(0.009, 0.35 * radii)
        delta *= np.minimum(1, cap / np.maximum(np.linalg.norm(delta, axis=2), 1e-9))[
            :, :, None
        ]
    result = {}
    for k, name in enumerate(names):
        line, curve = lines[name]
        x = delta[:, owner == k].copy()
        x[:, 1:-1] = 0.25 * x[:, :-2] + 0.5 * x[:, 1:-1] + 0.25 * x[:, 2:]
        result[name] = line, curve + x
    return result, dict(
        pairs=len(set(zip(owner[i], owner[j]))),
        peak_mm=float(1000 * np.linalg.norm(delta, axis=2).max()),
    )


def capped_volume(points, faces):
    """Close each open ring independently using its material centroid."""
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    _, ix, n = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    border = edges[ix[n == 1]]

    def signed(a, b, c):
        return np.einsum("tij,tij->t", a, np.cross(b, c)) / 6

    p = points - points.mean(1, keepdims=True)
    vol = signed(*(p[:, i] for i in faces.T))
    if len(border):
        graph = csr_matrix((np.ones(len(border)), border.T), shape=(p.shape[1],) * 2)
        _, components = connected_components(graph, directed=False)
        for label in np.unique(components[border[:, 0]]):
            a, b = border[components[border[:, 0]] == label].T
            vol += signed(p[:, b], p[:, a], p[:, a].mean(1, keepdims=True))
    return vol


def territories(x, tri, weights):
    for s in "LR":
        for label, prox, dist in [
            ("elbow", "upperarm", "lowerarm"),
            ("knee", "upperleg", "lowerleg"),
        ]:
            a, b = [
                sum(
                    w
                    for k, w in weights.items()
                    if k.startswith(key) and k.endswith("." + s)
                )
                for key in (prox, dist)
            ]
            w = a * b
            if not np.any(w):
                continue
            center = np.average(x, axis=0, weights=w)
            radius = np.sqrt(np.average(((x - center) ** 2).sum(1), weights=w))
            dist = np.linalg.norm(x - center, axis=1) / radius
            mask = (a + b > 0.55) & (dist < 2.15)
            faces = tri[mask[tri].all(1)]
            if len(faces) < 12:
                continue
            ids, rev = np.unique(faces, return_inverse=True)
            yield (
                label + "." + s,
                ids,
                rev.reshape(-1, 3),
                np.clip((2.05 - dist[ids]) / 1.25, 0, 1) ** 2,
            )


def preserve(skin, tri, weights, normal, edges, delta, tracks):
    """Estimate posed volume after tissue transport, project onto smooth radial modes."""
    from .body_sections import transfer_frames

    patches = list(territories(skin[0], tri, weights))
    if not patches:
        raise ValueError("No joint territories")
    ids = np.unique(np.concatenate([p[1] for p in patches]))
    rot = np.stack([transfer_frames(skin[0], x, edges)[ids] for x in skin])
    fields = []
    curves = []
    report = {}
    for name, idx, faces, w in patches:
        R = rot[:, np.searchsorted(ids, idx)]
        base = skin[:, idx] + np.einsum(
            "tvij,tvj->tvi", R, np.einsum("kt,kvi->tvi", tracks, delta[:, idx])
        )
        axis = normal[idx] * w[:, None]
        world = np.einsum("tvij,vj->tvi", R, axis)
        vol = capped_volume(base, faces)
        derivative = (capped_volume(base + 0.0001 * world, faces) - vol) / 0.0001
        if min(vol) <= 0 or min(derivative) <= 0:
            raise ValueError("Invalid oriented joint patch " + name)
        x = np.clip((vol[0] - vol) / derivative, -0.008, 0.008)
        after = capped_volume(base + x[:, None, None] * world, faces)
        field = np.zeros_like(normal)
        field[idx] = axis
        fields.append(field)
        curves.append(x)
        report[name] = dict(
            before=float(np.max(abs(vol / vol[0] - 1))),
            after=float(np.max(abs(after / vol[0] - 1))),
            peak_mm=float(abs(x).max() * 1000),
        )
    return np.concatenate([delta, fields]), np.concatenate([tracks, curves]), report
