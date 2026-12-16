"""Adaptive two-axis section networks on a calibrated, visible surface chart."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .curve_sections import CurveSections
from .observations import _unit, geometry_signature, topology
from .projection import project_camera
from .relief import Relief, _normalize


@dataclass(frozen=True)
class SectionNetwork:
    """Shared nodes and their row/column incidences in sections.rows."""

    sections: CurveSections
    xy: np.ndarray
    node_index: np.ndarray
    direction: np.ndarray
    confidence: np.ndarray
    spacing: np.ndarray
    leaves: tuple
    report: dict


def _cells(conf, spacing, levels, threshold):
    # Accumulate one quarter of each leaf footprint at each corner, including
    # T-junctions. A second direction must not double the observation weight.
    h, w = conf.shape
    ys, xs = np.nonzero(conf)
    if not len(xs):
        raise ValueError("no supported observations in chart")
    y, x = (
        np.mgrid[
            ys.min() // spacing : ys.max() // spacing + 1,
            xs.min() // spacing : xs.max() // spacing + 1,
        ].reshape(2, -1)
        * spacing
    )
    coverage = np.zeros((h, w))
    pitch = np.full((h, w), spacing, int)
    counts = []
    size = spacing

    def summed(a):
        return np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    support, energy = summed(conf > 0), summed(conf**2)

    for level in range(levels + 1):
        if not len(x):
            break
        # Integrate confidence over the interior. An isolated high score
        # cannot cause a large cell to subdivide across a hidden region.
        y0, x0 = np.minimum(y, h), np.minimum(x, w)
        y1, x1 = np.minimum(y + size, h), np.minimum(x + size, w)

        def total(a):
            return a[y1, x1] - a[y0, x1] - a[y1, x0] + a[y0, x0]

        pixels = total(support)
        active = pixels > 0
        split = (
            active & (total(energy) >= (threshold[level] * size) ** 2)
            if level < levels
            else np.zeros_like(active)
        )
        leaf = active & ~split
        counts.append(int(leaf.sum()))
        for dx, dy in ((0, 0), (0, size), (size, 0), (size, size)):
            u, v = x[leaf] + dx, y[leaf] + dy
            ok = (u < w) & (v < h)
            ij = v[ok], u[ok]
            np.add.at(coverage, ij, pixels[leaf][ok] / 4)
            np.minimum.at(pitch, ij, size)
        size //= 2
        x = np.repeat(x[split], 4) + np.tile([0, size, 0, size], split.sum())
        y = np.repeat(y[split], 4) + np.tile([0, 0, size, size], split.sum())
    return coverage, pitch, tuple(counts)


def _paths(xy, valid, xyz, labels, pitch, direction):
    # Detect pixel gaps even when neither endpoint of a coarse edge is masked.
    axis = 1 - direction
    dist = np.linalg.norm(np.diff(xyz, axis=axis), axis=2)
    reject = (np.diff(labels, axis=axis) != 0) | (dist > 3.5 * pitch)
    bad = ~valid.copy()
    if axis:
        bad[:, 1:] |= reject
    else:
        bad[1:] |= reject
    part = bad.cumsum(axis=axis)[tuple(xy.T[::-1])]
    transverse = xy[:, 1 - direction]
    along = xy[:, direction]
    order = np.lexsort((along, transverse))
    break_at = (np.diff(transverse[order]) != 0) | (np.diff(part[order]) != 0)
    yield from np.split(order, np.flatnonzero(break_at) + 1)


def build_section_network(
    vertices,
    faces,
    hits,
    relief,
    *,
    region=1.0,
    spacing=16,
    levels=2,
    min_confidence=0.08,
    refine_confidence=0.45,
):
    """Bind an adaptive row/column network to full-resolution camera hits.

    The chart defines sampling coordinates only. The signal and confidence
    come from a multi-view Relief on the same rest mesh. Pixel spacing must
    divide evenly through the requested number of dyadic levels. Set
    refine_confidence to a scalar or one threshold per subdivision.
    """
    from .sheet import _normals

    p = np.asarray(vertices, float)
    f = np.asarray(faces)
    tag, sig = topology(len(p), f), geometry_signature(p)
    if (
        not isinstance(relief, Relief)
        or hits.uv is not None
        or hits.topology != tag
        or hits.geometry != sig
        or relief.topology != tag
        or relief.geometry != sig
    ):
        raise ValueError(
            "expected matching raster hits and relief on the original surface"
        )
    threshold = np.asarray(refine_confidence, float)
    if (
        not isinstance(spacing, int)
        or not isinstance(levels, int)
        or spacing < 1
        or spacing > max(hits.shape)
        or levels < 0
        or levels >= spacing.bit_length()
        or spacing % (2**levels)
        or threshold.shape not in ((), (levels,))
        or not 0 < min_confidence <= 1
        or not np.all((threshold >= min_confidence) & (threshold <= 1))
    ):
        raise ValueError("invalid spacing, refinement levels or confidence thresholds")
    if (
        np.shape(relief.normal) != p.shape
        or np.shape(relief.offset) != (len(p),)
        or not np.isfinite(relief.normal).all()
        or not np.isfinite(relief.offset).all()
    ):
        raise ValueError("invalid relief field")
    if not len(hits.xy):
        raise ValueError("empty chart")
    region = _unit(region, (len(p),))
    weights = _unit(relief.weight, (len(p),)) * region
    conf = hits.project(weights, missing=0)
    valid = conf >= min_confidence
    conf[~valid] = 0
    area, steps, leaves = _cells(
        conf, spacing, levels, np.broadcast_to(threshold, (levels,))
    )
    y, x = np.nonzero(valid & (area > 0))
    if not len(x):
        raise ValueError("no supported grid nodes; reduce pixel spacing")
    xy = np.column_stack((x, y))
    lookup = np.full(hits.shape, -1, int)
    ij = tuple(hits.xy.T[::-1])
    lookup[ij] = np.arange(len(hits.xy))
    sel = lookup[y, x]
    ids = hits.ids[sel]
    bary = hits.bary[sel]
    # Renormalize measurements (not material bindings) at partial coverage.
    coeff = bary * weights[ids] / conf[y, x, None]
    delta = np.einsum(
        "ij,ijk->ik", coeff, (relief.normal * relief.offset[:, None])[ids]
    )
    xyz = np.zeros((*hits.shape, 3))
    xyz[ij] = np.einsum("ij,ijk->ik", hits.bary, p[hits.ids])
    nodes = xyz[y, x]
    normal = _normalize(np.einsum("ij,ijk->ik", bary, _normals(p, f)[ids]))
    _, J = project_camera(nodes, hits.camera)
    ray = np.cross(J[:, 0], J[:, 1])
    density = np.linalg.norm(ray, axis=1)
    if np.any(density < 1e-12):
        raise ValueError("degenerate chart camera")
    pitch = float(np.median(1 / np.sqrt(density)))
    incidence = np.abs(np.sum(normal * ray, axis=1)) / density
    footprint = area[y, x] / (density * np.maximum(incidence, 0.25))
    # Exclude geometrically close but disconnected chart layers.
    graph = sparse.csr_matrix(
        (np.ones(f.size, bool), (f.ravel(), np.roll(f, 1, axis=1).ravel())),
        shape=(len(p), len(p)),
    )
    labels = np.full(hits.shape, -1, int)
    labels[ij] = connected_components(graph, directed=False)[1][hits.ids[:, 0]]
    origins, frames, parts, distances, directions = [], [], [], [], []
    for direction in (0, 1):
        for part in _paths(xy, valid, xyz, labels, pitch, direction):
            center = part[len(part) // 2]
            n = normal[center]
            along = (-1 if direction == 0 else 1) * np.cross(
                n, J[center, 1 - direction]
            )
            if np.dot(along, J[center, direction]) < 0:
                along = -along
            if np.linalg.norm(along) < 1e-10:
                continue
            tangent = along / np.linalg.norm(along)
            frames.append(np.column_stack((tangent, np.cross(n, tangent), n)))
            origins.append(nodes[center])
            d = np.r_[
                0.0, np.linalg.norm(np.diff(nodes[part], axis=0), axis=1).cumsum()
            ]
            distances.append(d - d[len(d) // 2])
            parts.append(part)
            directions.append(direction)
    if not parts:
        raise ValueError("no regular chart frames")
    node = np.concatenate(parts)
    station = np.repeat(np.arange(len(parts)), [len(a) for a in parts])
    frames = np.asarray(frames)
    local = np.einsum("nji,nj->ni", frames[station], delta[node])
    rows = sparse.csr_matrix(
        (bary[node].ravel(), ids[node].ravel(), 3 * np.arange(len(node) + 1)),
        shape=(len(node), len(p)),
    )
    rows.eliminate_zeros()
    sections = CurveSections(
        np.asarray(origins),
        frames,
        station,
        np.concatenate(distances),
        rows,
        local,
        conf[y, x][node],
        footprint[node] / np.bincount(node)[node],
        tag,
        sig,
    )
    finest = spacing // 2**levels
    selected = steps[y, x]
    requested = int((hits.project(region, missing=0) > 0).sum())
    counts = {int(k): int(v) for k, v in zip(*np.unique(selected, return_counts=True))}
    report = dict(
        chart_pixels=requested,
        supported_pixels=int(valid.sum()),
        support_fraction=float(valid.sum() / requested),
        nodes=len(xy),
        spacing_px=counts,
        finest_fraction=counts.get(finest, 0) / len(xy),
        uniform_nodes=int(valid[::finest, ::finest].sum()),
    )
    return SectionNetwork(
        sections, xy, node, np.asarray(directions), conf[y, x], selected, leaves, report
    )
