"""Shape response of independent muscle meshes and transfer to a separate skin."""

import numpy as np


def joint_clearance(left, right, pose_left, pose_right):
    """Closest sampled vertices across two rigid joint sides in each pose.
    Unsigned upper bound on surface gap. Does not detect intersections or cartilage.
    """
    from scipy.spatial import cKDTree

    a, b, x, y = [np.asarray(v, float) for v in (left, right, pose_left, pose_right)]
    if (
        any(v.ndim != 2 or v.shape[1] != 3 or not len(v) for v in (a, b))
        or x.ndim != 3
        or x.shape[1:] != (4, 4)
        or y.shape != x.shape
        or not len(x)
        or not all(np.isfinite(v).all() for v in (a, b, x, y))
    ):
        raise ValueError("Invalid joint samples")
    for m in (x, y):
        r = m[:, :3, :3]
        if not np.allclose(
            r.transpose(0, 2, 1) @ r, np.eye(3), atol=1.0e-5
        ) or not np.allclose(m[:, 3], [0, 0, 0, 1]):
            raise ValueError("Rigid transforms required")
    local = np.linalg.solve(x, y)
    tree = cKDTree(a)
    return np.array([tree.query(b @ t[:3, :3].T + t[:3, 3])[0].min() for t in local])


def section_response(
    vertices, weights, transforms, *, axis=None, sections=11, limit=0.24,
    return_lines=False
):
    """Estimate length on a material centreline and the transverse volume correction.
    Inputs in rest space, transforms T x B x 4 x 4 map rest to pose. Returns
    the radial field, its signed track and the posed centreline length. A geometric
    constant-volume approximation, not a force law or measured muscle activation.
    """
    p, w, m = map(lambda v: np.asarray(v, float), (vertices, weights, transforms))
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or len(p) < 4
        or w.ndim != 2
        or w.shape[0] != len(p)
        or m.ndim != 4
        or m.shape[1:] != (w.shape[1], 4, 4)
        or not len(m)
        or not isinstance(sections, int)
        or sections < 3
        or not 0 < limit < 1
        or not all(np.isfinite(v).all() for v in (p, w, m))
        or (w < 0).any()
        or not np.allclose(w.sum(1), 1, atol=1.0e-6)
    ):
        raise ValueError("Invalid muscle samples or binding")
    q = p - p.mean(0)
    a = np.linalg.eigh(q.T @ q)[1][:, -1] if axis is None else np.asarray(axis, float)
    if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1.0e-9:
        raise ValueError("Invalid fibre axis")
    a = a / np.linalg.norm(a)
    u = q @ a
    if np.ptp(u) < 1.0e-8:
        raise ValueError("Zero muscle length")
    t = (u - u.min()) / np.ptp(u)
    s = np.linspace(0.0, 1.0, sections)
    basis = np.exp(-0.5 * ((s[:, None] - t) * (sections - 1) / 0.83) ** 2)
    if np.any(basis.sum(1) < 1.0e-12):
        raise ValueError("Empty muscle section")
    basis /= basis.sum(1, keepdims=True)
    line = basis @ p
    # Transform the weighted first moment of each section, not its bounding box.
    moment = np.einsum(
        "sn,nb,nk->sbk", basis, w, np.column_stack([p, np.ones(len(p))]), optimize=True
    )
    curve = np.einsum("tbij,sbj->tsi", m[:, :, :3], moment, optimize=True)
    length = np.linalg.norm(np.diff(curve, axis=1), axis=-1).sum(1)
    reference = np.linalg.norm(np.diff(line, axis=0), axis=-1).sum()
    if min(reference, length.min()) < 1e-9:
        raise ValueError("Collapsed muscle")
    scale = np.clip(np.sqrt(reference / length) - 1, -limit, limit)
    radial = p - np.column_stack([np.interp(t, s, coord) for coord in line.T])
    radial -= (radial @ a)[:, None] * a
    response = radial * np.sin(np.pi * t)[:, None] ** 1.6, scale, length
    if return_lines:
        return (*response, line, curve)
    return response


def _support(points, samples, fields, radius, neighbors, *, outward=None):
    """Compact support. Filter opposing radial samples before averaging a section."""
    from scipy.spatial import cKDTree

    tree = cKDTree(samples)
    distance, idx = tree.query(
        points,
        k=list(range(1, 1 + min(neighbors, tree.n))),
        distance_upper_bound=radius,
    )
    strength = np.maximum(0, 1 - (distance / radius) ** 2) ** 2
    delta = np.vstack([fields, np.zeros((1, 3))])[idx]
    if outward is not None:
        strength[np.einsum("vki,vi->vk", delta, outward) < 0] = 0
    peak = strength.max(1)
    strength /= np.maximum(1.0e-10, strength.sum(1, keepdims=True))
    return idx, delta, strength, peak


def skin_response(skin, normals, sources, *, radius=0.032, neighbors=12):
    """Map independent muscle deltas onto nearby dermis using one shared support budget.
    Each source value is (rest points, radial deformation, track). Requires SciPy.
    """
    p, n = np.asarray(skin, float), np.asarray(normals, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or p.shape != n.shape
        or not len(p)
        or not np.isfinite(p).all()
        or not np.isfinite(n).all()
        or not sources
        or not isinstance(neighbors, int)
        or neighbors < 1
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Invalid skin support")
    n = n / np.maximum(1e-10, np.linalg.norm(n, axis=-1, keepdims=True))
    pts = []
    fields = []
    labels = []
    for j, (v, delta, track) in enumerate(sources.values()):
        v = np.asarray(v, float)
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or len(v) == 0
            or v.shape != np.shape(delta)
            or np.ndim(track) != 1
            or not len(track)
            or not all(np.isfinite(x).all() for x in (v, delta, track))
        ):
            raise ValueError("Invalid muscle field")
        pts.append(v)
        fields.append(delta)
        labels.extend([j] * len(v))
    idx, delta, strength, peak = _support(
        p, np.vstack(pts), np.vstack(fields), radius, neighbors
    )
    strength *= peak[:, None]
    near = np.array(labels + [-1])[idx]
    signal = (delta * n[:, None]).sum(2) * strength
    out = {}
    for j, (name, (_, _, track)) in enumerate(sources.items()):
        height = np.sum(signal * (near == j), axis=1)
        if np.any(height):
            out[name] = (n * height[:, None], track)
    return out


def muscle_envelope(
    skin, normals, edges, sources, *, radius=0.046, smoothing=3, limit=0.014,
    return_support=False
):
    """Blend resting relief and contraction from registered superficial muscle surfaces.

    Each source supplies (points, radial field, length response, resting offset,
    vertex mask). The radial field is in rest space as returned by section_response.
    Joint masks separate adjacent body parts. The shared support budget bounds
    overlap, and mesh diffusion avoids smoothing across a nearby arm or chest.
    Returns a rest displacement and modes for layer_slip.layered_modes.
    """
    from scipy import sparse

    p, n = np.asarray(skin, float), np.asarray(normals, float)
    e = np.asarray(edges)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or n.shape != p.shape
        or not np.isfinite(p).all()
        or not np.isfinite(n).all()
        or not sources
        or e.ndim != 2
        or e.shape[1] != 2
        or not np.issubdtype(e.dtype, np.integer)
        or (e.size and (e.min() < 0 or e.max() >= len(p)))
        or not isinstance(smoothing, int)
        or smoothing < 0
        or not np.isfinite([radius, limit]).all()
        or min(radius, limit) <= 0
    ):
        raise ValueError("Invalid surface or envelope parameters")
    n = n / np.maximum(1.0e-10, np.linalg.norm(n, axis=1, keepdims=True))
    src, dst = np.vstack([e, e[:, ::-1]]).T
    L = sparse.csr_matrix(
        (np.ones(len(src)), (src, dst)), shape=(len(p), len(p))
    ) + sparse.eye(len(p))
    L = sparse.diags(1 / np.asarray(L.sum(1)).ravel()) @ L
    fields = {}
    total = np.zeros(len(p))
    frames = None
    for name, (points, radial, track, height, mask) in sources.items():
        v, r, t = map(lambda x: np.asarray(x, float), (points, radial, track))
        mask = np.broadcast_to(np.asarray(mask, float), (len(p),))
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not len(v)
            or r.shape != v.shape
            or t.ndim != 1
            or not len(t)
            or (frames is not None and len(t) != frames)
            or not all(np.isfinite(x).all() for x in (v, r, t, height, mask))
            or (mask < 0).any()
            or (mask > 1).any()
        ):
            raise ValueError("Invalid muscle source")
        frames = len(t)
        sel = np.flatnonzero(mask > 0)
        if not len(sel):
            continue
        _, delta, weights, peak = _support(p[sel], v, r, radius, 10, outward=n[sel])
        d = np.einsum("vk,vki->vi", weights, delta)
        rise = (d * n[sel]).sum(1)
        # Ignore the back of a muscle and taper towards tendinous ends.
        facing = np.clip(rise / np.maximum(0.006, np.linalg.norm(d, axis=1)), 0, 1)
        strength = np.zeros(len(p))
        strength[sel] = facing * peak
        dynamic = np.zeros_like(p)
        dynamic[sel] = (0.72 * rise[:, None] * n[sel] + 0.28 * d) * strength[sel, None]
        a = np.column_stack([strength, dynamic])
        for _ in range(smoothing):
            a = 0.5 * (a + L @ a)
            a[mask == 0] = 0
        a *= mask[:, None]
        if not a.any():
            continue
        fields[name] = (a, height, t)
        total += a[:, 0]
    scale = 1 / np.maximum(1, total)
    rest = sum((a[:, 0] * height for a, height, _ in fields.values()), np.zeros(len(p)))
    rest = n * np.clip(rest * scale, -limit, limit)[:, None]
    modes = {k: (a[:, 1:] * scale[:, None], t) for k, (a, _, t) in fields.items()}
    if return_support:
        return rest, modes, {k: a[:, 0] * scale for k, (a, _, _) in fields.items()}
    return rest, modes
