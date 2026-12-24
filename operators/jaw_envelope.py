"""Scale-independent restoration of the cheek, chin and submental envelope.

Input: a registered head, Z up and looking along -Y. Eye and mouth groups
define the metric; any separate eye shells, sockets and open collars stay fixed.
"""

import numpy as np


def _fade(t):
    u = np.clip(t, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _diffuse(p, edges, mobile, sigma):
    # Integrate on the actual graph. Keep the fixed neighbours as Dirichlet
    # samples. Inverse-length conductance, local time step scales with area.
    from scipy.sparse import csr_matrix, diags, eye
    from scipy.sparse.linalg import splu

    i, j = edges.T
    d = np.maximum(np.linalg.norm(p[i] - p[j], axis=1), 1.0e-7)
    C = csr_matrix((1.0 / d, (i, j)), shape=(len(p), len(p)))
    C = C + C.T
    total = np.asarray(C.sum(axis=1)).ravel()
    area = np.bincount(np.r_[i, j], np.tile(d, 2), minlength=len(p))
    idx = np.flatnonzero(mobile > 1.0e-5)
    if not len(idx):
        return p.copy()
    L = (diags(total) - C)[idx]
    dt = 2 * sigma**2 * mobile[idx] / (3 * np.maximum(area[idx], 1e-10))
    A = diags(dt) @ L
    factor = splu((eye(len(idx)) + A[:, idx]).tocsc())
    q = p.copy()
    for _ in range(3):
        q[idx] += factor.solve(-(A @ q))
    return q


def envelope(
    points,
    faces,
    edges,
    *,
    eyes,
    mouth,
    fixed,
    depth=0.097,
    breadth=0.051,
    lower_ratio=1.57,
    radius=0.101,
):
    """Recover soft tissue support without moving the features or socket rim.

    depth, breadth and radius are fractions of interocular distance.
    lower_ratio measures eye line to bottom of chin, not nose to neck.
    """
    p = np.asarray(points, float)
    e = np.asarray(edges, int)
    t = np.asarray(faces, int)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or not len(e):
        raise ValueError("Expected a nonempty finite head surface")
    eyeballs = p[eyes]
    lip = p[mouth]
    if not len(lip) or not len(eyeballs) or radius < 0:
        raise ValueError("Missing bilateral ocular or lip landmarks")
    axis = np.median(lip[:, 0])
    halves = [eyeballs[(eyeballs[:, 0] - axis) * s > 0] for s in (-1, 1)]
    if not min(map(len, halves)):
        raise ValueError("Two eye centres required")
    l, r = [a.mean(axis=0) for a in halves]
    eye = (l + r) / 2
    unit = r[0] - l[0]
    if unit <= 1.0e-7:
        raise ValueError("Zero interocular distance")
    # Normalised depths and vertical distance below the eye line.
    local = (p - eye) / unit
    x, y, z = local.T
    u = abs(x)
    v = -z
    m = -np.median(z[mouth])
    depth_lip = -np.percentile(y[mouth], 2)
    centre = (u < 0.22) & (-y > depth_lip - 0.49) & (v > m)
    if not centre.any() or m <= 0:
        raise ValueError("Check head orientation")
    bottom = v[centre].max()
    rise = np.clip(bottom - lower_ratio, -0.12, 0.14)
    # Distinguish the lip corners from the supporting lateral cheek pad.
    influence = (
        _fade((v - 0.195) / 0.23)
        * _fade((v.max() - v) / 0.26)
        * _fade((0.99 - y) / 0.72)
        * _fade((1.12 - u) / 0.25)
    )
    lip_guard = 1.0 - _fade((0.53 - u) / 0.17) * _fade((0.27 - abs(v - m)) / 0.14)
    bridge = _fade((u - 0.21) / 0.24)
    influence *= lip_guard * _fade(np.maximum((u - 0.19) / 0.21, (v - m - 0.01) / 0.18))
    influence[fixed] = 0.0
    # Protect any boundary, including the zipper between the head and torso.
    pairs = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    unique, count = np.unique(pairs, axis=0, return_counts=True)
    influence[unique[count != 2].ravel()] = 0.0
    # Sparse weights and open mouth seams can cut through the fitted patch.
    # Fade by distance to those anchors, never by a binary vertex mask.
    from scipy.spatial import cKDTree

    pinned = np.asarray(fixed).copy()
    pinned[unique[count != 2].ravel()] = True
    if pinned.any():
        distance = cKDTree(local[pinned]).query(local)[0]
        influence *= _fade(distance / 0.28)
    pad = (
        np.exp(-0.5 * ((v - (m - 0.12)) / 0.45) ** 2 - 0.5 * ((u - 0.59) / 0.36) ** 2)
        * bridge
    )
    pad *= _fade((0.62 - y) / 0.59)
    drift = np.zeros_like(p)
    drift[:, 0] = np.sign(x) * breadth * pad
    drift[:, 1] = -depth * pad
    jaw = _fade((v - m - 0.1) / max(0.15, bottom - m - 0.12)) * _fade((0.77 - y) / 0.66)
    drift[:, 2] = rise * jaw
    # Diffuse both the support field and the original tangents. On a
    # resampled mesh limit the normal component of Laplacian shrink.
    # Let the support diffuse outside the edit mask, up to the actual locks.
    fit = local + drift * influence[:, None]
    soft = _diffuse(fit, e, influence, radius)
    a, b, c = fit[t].transpose(1, 0, 2)
    nn = np.cross(b - a, c - a)
    n = np.array(
        [np.bincount(t.ravel(), np.repeat(d, 3), minlength=len(p)) for d in nn.T]
    ).T
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-10)
    correction = ((soft - fit) * n).sum(1)
    shift = (
        drift * influence[:, None]
        + (soft - fit) * influence[:, None] * 0.68
        + n * np.clip(correction, -0.065, 0.065)[:, None] * influence[:, None] * 0.32
    )
    smooth = _diffuse(shift, e, (~pinned).astype(float), radius * 1.07)
    q = p + unit * smooth
    # Prevent inverted triangles and excessive compression under the mandible.
    a, b, c = p[t].transpose(1, 0, 2)
    ref = np.cross(b - a, c - a)
    norm2 = np.einsum("ij,ij->i", ref, ref)
    for _ in range(12):
        a, b, c = q[t].transpose(1, 0, 2)
        area = np.einsum("ij,ij->i", np.cross(b - a, c - a), ref)
        bad = (area < 0.23 * norm2) & (norm2 > (unit * 1.0e-6) ** 4)
        if not bad.any():
            break
        smooth = _diffuse(smooth, e, (influence > 0).astype(float), radius * 0.3)
        q = p + unit * smooth
    if bad.any():
        raise ValueError("Unsafe mandible fit")
    return q


def fair_transition(points, faces, edges, field, *, fixed, radius, limit):
    """Relax only the observed join of a fitted surface, preserving identity.

    The existing point-domain socket field rises from zero on the face to one
    on the throat. Both ends, all boundary loops and protected features stay
    fixed. Radius and the per-vertex travel limit are in mesh units. The output
    is an additive displacement for a relative key on the original binding.
    """
    p = np.asarray(points, float)
    f = np.asarray(faces, int)
    e = np.asarray(edges, int)
    a = np.asarray(field, float)
    pinned = np.array(fixed, bool, copy=True)
    if (p.ndim != 2 or p.shape[1] != 3 or a.shape != (len(p),)
            or pinned.shape != a.shape or f.ndim != 2 or f.shape[1] != 3
            or e.ndim != 2 or e.shape[1] != 2 or not len(f) or not len(e)
            or not np.isfinite(p).all() or not np.isfinite(a).all()
            or not np.isfinite([radius, limit]).all() or min(radius, limit) <= 0
            or min(f.min(), e.min()) < 0 or max(f.max(), e.max()) >= len(p)):
        raise ValueError("Invalid surface, join or travel limit")
    pairs, count = np.unique(np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
                             axis=0, return_counts=True)
    pinned[pairs[count != 2].ravel()] = True
    pinned |= (a <= 0) | (a >= 1)
    w = 4 * _fade(a) * (1 - _fade(a))
    w[pinned] = 0.
    if not np.any(w > 1.e-5):
        return np.zeros_like(p)
    def areas(v):
        x, y, z = v[f].transpose(1, 0, 2)
        return np.cross(y - x, z - x)
    ref = areas(p)
    normals = np.stack([np.bincount(f.ravel(), np.repeat(v, 3), minlength=len(p))
                        for v in ref.T], axis=-1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-18)
    relaxed = _diffuse(p, e, w, radius)
    d = np.sum((relaxed - p) * normals, axis=1)
    delta = normals * (limit * w * np.tanh(d / limit))[:, None]
    denom = np.sum(ref * ref, axis=1)
    for _ in range(12):
        if np.all(np.sum(areas(p + delta) * ref, axis=1) >= .55 * denom):
            return delta
        delta *= .5
    raise ValueError("Unsafe socket transition")


def projection_return(points, *, eyes, mouth):
    """Weight of unprojected neck shader outside the reliable facial field.

    The blend is expressed in bind space. Temporal shadow, skewed source UV
    and pigment-derived bump should not be dragged below the mandibular rim.
    """
    p = np.asarray(points, float)
    o = p[eyes]
    axis = np.median(p[mouth, 0])
    if not len(o) or min(axis - o[:, 0].min(), o[:, 0].max() - axis) <= 0:
        raise ValueError("Eye centres must straddle the lip midline")
    a, b = (o[(o[:, 0] - axis) * s > 0].mean(0) for s in (-1, 1))
    scale = b[0] - a[0]
    x, y, z = ((p - (a + b) / 2) / scale).T
    gap = -np.median(z[mouth])
    # Towards the ramus the edge rises, towards the chin it descends.
    back = _fade((y + 0.54) / 0.71)
    side = _fade((abs(x) - 0.16) / 0.66)
    border = gap + 0.48 - 0.27 * side - 0.31 * back
    tissue = _fade((-z - border + 0.27) / 0.46)
    tissue *= _fade((0.54 - y) / 0.36)
    tissue = np.maximum(tissue, _fade((-z - gap - 0.42) / 0.29))
    tissue[mouth | eyes] = 0.0
    return tissue


def transfer(mesh, field, name="aw_socket_transition"):
    """Update an existing animated socket without replacing its shader tree."""
    a = mesh.attributes.get(name)
    if not a or len(a.data) != len(field) or a.domain != "POINT":
        raise ValueError("Expected the original socket transition")
    buf = np.empty(len(field), dtype="f")
    a.data.foreach_get("value", buf)
    a.data.foreach_set("value", np.maximum(buf, field).astype("f"))
    mesh.update()
