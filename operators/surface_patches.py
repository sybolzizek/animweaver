"""Triangle surface cuts with shared intersections, component extraction and solid skins."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Patch:
    points: np.ndarray
    faces: np.ndarray
    source: np.ndarray
    t: np.ndarray

    def sample(self, values):
        """Interpolate numeric source point data, including vector attributes."""
        a, b = np.asarray(values)[self.source].swapaxes(0, 1)
        return a + (b.astype(float) - a) * self.t.reshape((-1,) + (1,) * (a.ndim - 1))


def cut(points, triangles, field, level=0):
    """Keep field >= level. Return edge-connected patches with source correspondence."""
    p = np.asarray(points, float)
    f = np.asarray(triangles)
    v = np.asarray(field, float) - level
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or v.shape != (len(p),)
        or not np.isfinite(p).all()
        or not np.isfinite(v).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or not len(f)
        or f.min() < 0
        or f.max() >= len(p)
    ):
        raise ValueError("invalid indexed field")
    a, b, c = p[f].transpose(1, 0, 2)
    if np.any(np.linalg.norm(np.cross(b - a, c - a), axis=1) == 0):
        raise ValueError("degenerate triangle")
    keep = v[f] >= 0
    faces = f[keep.all(1)].tolist()
    crossings = {}
    for face in f[keep.any(1) & ~keep.all(1)].tolist():
        poly = []
        for i, j in zip(face, face[1:] + face[:1]):
            if v[i] >= 0:
                poly.append(i)
            if (v[i] < 0 < v[j]) or (v[j] < 0 < v[i]):
                key = (min(i, j), max(i, j))
                poly.append(crossings.setdefault(key, len(p) + len(crossings)))
        faces.extend([[poly[0], poly[k], poly[k + 1]] for k in range(1, len(poly) - 1)])
    if not faces:
        return []
    parent = list(range(len(faces)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = {}
    for k, face in enumerate(faces):
        for i, j in zip(face, face[1:] + face[:1]):
            if (i, j) in edges:
                raise ValueError("inconsistent winding or nonmanifold edge")
            edges[i, j] = k
            if (j, i) in edges:
                parent[root(k)] = root(edges[j, i])
    groups = {}
    for k, face in enumerate(faces):
        groups.setdefault(root(k), []).append(face)
    ids = np.arange(len(p))
    source = np.vstack(
        (np.column_stack((ids, ids)), np.array(list(crossings), int).reshape(-1, 2))
    )
    i, j = source[len(p) :].T
    t = np.r_[np.zeros(len(p)), v[i] / (v[i] - v[j])]
    pts = p[source[:, 0]] * (1 - t[:, None]) + p[source[:, 1]] * t[:, None]
    result = []
    for group in groups.values():
        idx, inv = np.unique(group, return_inverse=True)
        result.append(Patch(pts[idx], inv.reshape(-1, 3), source[idx], t[idx]))
    return result


def skin(points, faces, thickness, *, gap=0):
    """Closed triangular shell. Face groups 0 outer, 1 inner, 2 rim."""
    p = np.asarray(points, float)
    f = np.asarray(faces)
    n = len(p)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or not len(f)
        or f.min() < 0
        or f.max() >= n
    ):
        raise ValueError("invalid mesh")
    a, b, c = p[f].transpose(1, 0, 2)
    ref = np.cross(b - a, c - a)
    normal = np.zeros_like(p)
    for k in range(3):
        np.add.at(normal, f[:, k], ref)
    lengths = np.linalg.norm(normal, axis=1)
    h = np.broadcast_to(np.asarray(thickness, float), (n,))
    g = np.broadcast_to(np.asarray(gap, float), (n,))
    if (lengths == 0).any() or (h <= 0).any() or not np.isfinite(h + g).all():
        raise ValueError("invalid normals or thickness")
    normal /= lengths[:, None]
    outer = p + normal * (h + g)[:, None]
    inner = p + normal * g[:, None]
    for q in (outer, inner):
        a, b, c = q[f].transpose(1, 0, 2)
        if ((np.cross(b - a, c - a) * ref).sum(1) <= 0).any():
            raise ValueError("offset inverts triangle")
    faces, groups = shell_topology(f, n)
    return np.vstack([outer, inner]), faces, groups


def shell_topology(f, n):
    """Stitch two copies of validated oriented faces around all boundary loops."""
    e = np.stack([f, np.roll(f, -1, axis=1)], axis=-1).reshape(-1, 2)
    if len(np.unique(e, axis=0)) != len(e):
        raise ValueError("inconsistent winding")
    _, idx, count = np.unique(
        np.sort(e, axis=1), axis=0, return_index=True, return_counts=True
    )
    i, j = e[idx[count == 1]].T
    if len(np.unique(i)) != len(i):
        raise ValueError("pinched boundary")
    rim = np.vstack([np.c_[j, i, i + n], np.c_[j, i + n, j + n]])
    return (
        np.vstack([f, f[:, ::-1] + n, rim]),
        np.repeat([0, 1, 2], [len(f), len(f), len(rim)]),
    )


def bend(points, origin, direction, normal, radius):
    """Curl the positive half-space around a cylindrical hinge. Same transform for both skins."""
    p = np.asarray(points, float)
    o, d, n = map(lambda x: np.asarray(x, float), (origin, direction, normal))
    if (
        any(x.shape != (3,) or not np.isfinite(x).all() for x in (o, d, n))
        or not np.isfinite(radius)
        or radius <= 0
        or not np.linalg.norm(n)
    ):
        raise ValueError("invalid hinge")
    n = n / np.linalg.norm(n)
    d = d - n * (d @ n)
    if np.linalg.norm(d) < 1e-10:
        raise ValueError("tangent required")
    d = d / np.linalg.norm(d)
    x = np.maximum((p - o) @ d, 0)
    r = radius - (p - o) @ n
    if (r[x > 0] <= 0).any():
        raise ValueError("bend radius too small")
    return (
        p
        + np.outer(r * np.sin(x / radius) - x, d)
        + np.outer(r * (1 - np.cos(x / radius)), n)
    )
