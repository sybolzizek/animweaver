"""Ordered shell fitting on a shared triangular support, in world units."""

from dataclasses import dataclass
import heapq
import numpy as np
from .surface_patches import shell_topology


@dataclass
class Layer:
    points: np.ndarray
    faces: np.ndarray
    groups: np.ndarray
    indices: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    gap: np.ndarray
    support: np.ndarray


def envelope(p, f, lower, slope):
    """Least majorant with bounded edge slopes on this patch, including disconnected islands."""
    if not np.isfinite(slope) or slope < 0:
        raise ValueError("invalid slope")
    graph = [[] for _ in p]
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    cost = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) * slope
    for (i, j), w in zip(edges.tolist(), cost.tolist()):
        graph[i].append((j, w))
        graph[j].append((i, w))
    h = lower.copy()
    queue = [(-v, i) for i, v in enumerate(h.tolist())]
    heapq.heapify(queue)
    while queue:
        neg, i = heapq.heappop(queue)
        if -neg < h[i]:
            continue
        for j, w in graph[i]:
            if -neg - w > h[j]:
                h[j] = -neg - w
                heapq.heappush(queue, (neg + w, j))
    return h


class Stack:
    """Use outward wound faces. Heights are along unit rays, not closest-point distances."""

    def __init__(self, points, faces, directions):
        self.p = np.array(points, float, copy=True)
        self.f = np.array(faces, copy=True)
        p, f = self.p, self.f
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or not np.isfinite(p).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or f.dtype.kind not in "iu"
            or not len(f)
            or f.min() < 0
            or f.max() >= len(p)
        ):
            raise ValueError("invalid support")
        d = np.broadcast_to(np.asarray(directions, float), p.shape)
        n = np.linalg.norm(d, axis=1)
        if not np.isfinite(n).all() or (n == 0).any():
            raise ValueError("invalid directions")
        self.d = d / n[:, None]
        a, b, c = p[f].transpose(1, 0, 2)
        if ((np.cross(b - a, c - a)[:, None, :] * self.d[f]).sum(2) <= 0).any():
            raise ValueError("directions must point out")
        self.top = np.zeros(len(p))
        self.owner = np.full(len(p), -1)
        self.count = 0

    def add(self, selection, thickness, *, clearance=0, slope=None, max_gap=None):
        """Select faces by boolean mask. Scalar or full vertex arrays for thickness/clearance."""
        mask = np.asarray(selection)
        if mask.dtype.kind != "b" or mask.shape != (len(self.f),) or not mask.any():
            raise ValueError("empty or invalid footprint")
        ids, inv = np.unique(self.f[mask], return_inverse=True)
        f = inv.reshape(-1, 3)
        p = self.p[ids]

        def values(x):
            return np.broadcast_to(np.asarray(x, float), self.top.shape)[ids]

        t, g = values(thickness), values(clearance)
        if not np.isfinite(t + g).all() or (t <= 0).any() or (g < 0).any():
            raise ValueError("invalid thickness or clearance")
        lower = self.top[ids] + g
        h = lower if slope is None else envelope(p, f, lower, slope)
        gap = h - self.top[ids]
        if max_gap is not None and (
            not np.isfinite(max_gap) or gap.max() > max_gap + 1e-12
        ):
            raise ValueError("unsupported span exceeds max_gap")
        faces, groups = shell_topology(f, len(p))
        xyz = np.vstack([p + self.d[ids] * z[:, None] for z in (h + t, h)])
        for q in np.split(xyz, 2):
            a, b, c = q[f].transpose(1, 0, 2)
            if (
                (np.cross(b - a, c - a)[:, None, :] * self.d[ids][f]).sum(2) <= 0
            ).any():
                raise ValueError("folded layer")
        result = Layer(xyz, faces, groups, ids, h, h + t, gap, self.owner[ids])
        self.top[ids] = h + t
        self.owner[ids] = self.count
        self.count += 1
        return result
