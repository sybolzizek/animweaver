"""Estimate construction primitives from calibrated RGB silhouettes and semantic patches."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree


def branches(views, span, resolution=160):
    """Extract unbranched medial paths from the shared silhouette volume."""
    from skimage.morphology import skeletonize
    import networkx as nx

    if len(views) < 3 or span <= 0 or resolution < 16:
        raise ValueError("need a calibrated volume")
    unit = span / resolution
    grid = (np.arange(resolution) - (resolution - 1) / 2) * unit
    x, y = np.meshgrid(grid, grid, indexing="ij")
    hull = np.empty((resolution,) * 3, bool)
    for i, z in enumerate(grid):
        p = np.c_[x.ravel(), y.ravel(), np.full(x.size, z)]
        keep = np.arange(len(p))
        for v in views:
            xy = np.rint(v.pixels(p[keep])).astype(int)
            valid = ((xy >= 0) & (xy < np.array(v.mask.shape[::-1]))).all(1)
            keep = keep[valid][v.mask[tuple(xy[valid, ::-1].T)]]
        hull[:, :, i] = False
        hull.reshape(-1, resolution)[keep, i] = True
    ijk = np.argwhere(skeletonize(hull))
    if len(ijk) < 2:
        return []
    radii = distance_transform_edt(hull)[tuple(ijk.T)] * unit
    g = nx.Graph()
    g.add_edges_from(cKDTree(ijk).query_pairs(1.75))
    paths = []
    for comp in nx.connected_components(g):
        tree = nx.minimum_spanning_tree(g.subgraph(comp))
        for start in tree:
            if tree.degree(start) == 2:
                continue
            for j in tree[start]:
                ids = [start, j]
                while tree.degree(ids[-1]) == 2:
                    ids.append(next(k for k in tree[ids[-1]] if k != ids[-2]))
                if ids[-1] > start and len(ids) > 4:
                    paths.append((grid[ijk[ids]], radii[ids]))
    return paths


def routes(lines, carrier, region, *, slenderness=10):
    """Keep tubular medial runs supported by a surface label. Join split runs."""
    p, f, labels = carrier
    tree = cKDTree(p[f].mean(1))
    runs = []
    for xyz, r in lines:
        if len(r) < 6:
            continue
        radius = np.median(r)
        if radius <= 0:
            continue
        good = np.where((r >= radius * 0.55) & (r < radius * 1.65))[0]
        for ids in np.split(good, np.where(np.diff(good) > 2)[0] + 1):
            if len(ids) < 6:
                continue
            path = xyz[ids]
            if np.mean(labels[tree.query(path)[1]] == region) < 0.2:
                continue
            if np.linalg.norm(np.diff(path, axis=0), axis=1).sum() < radius * 5:
                continue
            runs.append((path, np.median(r[ids])))
    while True:
        options = []
        for i, (a, ra) in enumerate(runs):
            for j, (b, rb) in enumerate(runs[:i]):
                if max(ra, rb) > 1.3 * min(ra, rb):
                    continue
                for u in (a, a[::-1]):
                    for v in (b, b[::-1]):
                        d = np.linalg.norm(u[-1] - v[0])
                        s = u[-1] - u[-5]
                        t = v[4] - v[0]
                        if d < 0.85 * min(ra, rb) and s @ t > 0.48 * np.linalg.norm(
                            s
                        ) * np.linalg.norm(t):
                            options.append(
                                (d, i, j, np.vstack([u, v[1:]]), (ra + rb) / 2)
                            )
        if not options:
            break
        _, i, j, path, r = min(options, key=lambda a: a[0])
        runs.pop(i)
        runs.pop(j)
        runs.append((path, r))
    output = []
    for path, r in runs:
        q = gaussian_filter1d(path, 1.65, axis=0, mode="nearest")
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if arc[-1] < slenderness * r:
            continue
        pitch = r * 0.63
        s = np.linspace(0, arc[-1], int(arc[-1] / pitch) * 8 + 1)
        c = np.stack([np.interp(s, arc, k) for k in q.T], axis=1)
        output.append((c, float(r), pitch))
    return output


def recess(points, paths):
    """Taper the old scan inside each sweep. Preserve the ends at junctions."""
    q = points.copy()
    for curve, r, _ in paths:
        d, i = cKDTree(curve).query(q)
        fade = np.clip((1.65 - d / r) * 2, 0, 1) * np.clip(
            np.minimum(i, len(curve) - 1 - i) / 15, 0, 1
        )
        q += (curve[i] - q) * (0.42 * fade[:, None])
    return q


def section_fit(p, f, view, sides=0):
    """Fit an axial circle or regular polygon to a calibrated component rim."""
    from .asset_mechanical import rim
    from scipy.optimize import least_squares

    if sides and sides < 3:
        raise ValueError("expected circle or polygon")
    n = len(p) // 2
    edges = rim(f, n)
    border = p[edges[:, 0]]
    # Vertices alone leave phase ambiguous on a minimally sampled polygon.
    if sides and len(edges) == sides:
        border = np.vstack([border, p[edges].mean(axis=1)])
    basis = np.vstack(
        (
            view.camera[0, :3] / view.scale[0],
            -view.camera[1, :3] / view.scale[1],
            view.axis,
        )
    )
    xy = (border @ basis.T)[:, :2]
    center = (xy.max(0) + xy.min(0)) / 2
    r = np.median(np.linalg.norm(xy - center, axis=1))
    if r < 1e-8:
        raise ValueError("collapsed section")

    def residual(params):
        cx, cy, radius, angle = params
        a = xy - [cx, cy]
        distance = np.linalg.norm(a, axis=1)
        if not sides:
            return distance - radius
        half = np.pi / sides
        theta = (np.arctan2(a[:, 1], a[:, 0]) - angle) % (2 * half) - half
        return distance * np.cos(theta) - radius * np.cos(half)

    fits = [
        least_squares(
            residual,
            [*center, r, angle],
            loss="soft_l1",
            f_scale=0.03 * r,
            bounds=(
                [*(center - 0.3 * r), 0.65 * r, -np.pi],
                [*(center + 0.3 * r), 1.4 * r, np.pi],
            ),
        )
        for angle in (
            np.linspace(0, 2 * np.pi / sides, 5, endpoint=False) if sides else [0]
        )
    ]
    best = min(fits, key=lambda fit: fit.cost)
    x, y, radius, phase = best.x
    z = p @ view.axis
    return dict(
        origin=(np.array([x, y, np.percentile(z[:n], 95)]) @ basis).tolist(),
        basis=basis.tolist(),
        radius=float(radius),
        phase=float(phase),
        sides=sides,
        depth=float(np.percentile(z[:n], 95) - np.percentile(z[n:], 5)),
        rms=float(np.sqrt(np.mean(best.fun**2))),
    )


def edge_path(p, f, *, radius):
    """Follow the longest ordered open-chart border and fair voxel-scale noise."""
    from .asset_mechanical import rim

    nxt = dict(rim(f, len(p) // 2))
    paths = []
    while nxt:
        i = next(iter(nxt))
        ids = []
        while i in nxt:
            ids.append(i)
            i = nxt.pop(i)
        paths.append(ids)
    q = p[max(paths, key=len)]
    pitch = np.median(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1))
    q = gaussian_filter1d(q, max(1, radius / pitch), axis=0, mode="wrap")
    return np.vstack([q, q[0]])
