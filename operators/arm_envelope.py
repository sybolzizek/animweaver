"""Signed muscle envelopes from a registered atlas on dense, posed production skins.

Measurements in the atlas are metres. The recipient mesh and joints share bind
space. No mesh indices, character proportions or pose times are stored here.
"""

import numpy as np
from .arm_profile import _ease, _unit

# (segment, broad group, prominence/radius, contractile fraction).
_MAP = {
    "acromial part of deltoid": (0, "cap", 0.295, 0.01),
    "clavicular part of deltoid": (0, "cap", 0.278, 0.03),
    "scapular spinal part of deltoid": (0, "cap", 0.17, 0.00),
    "long head of biceps brachii": (0, "flexors", 0.292, 0.165),
    "short head of biceps brachii": (0, "flexors", 0.238, 0.139),
    "brachialis muscle": (0, "side", 0.162, 0.056),
    "lateral head of triceps brachii": (0, "extensors", 0.25, -0.027),
    "long head of triceps brachii": (0, "extensors", 0.188, -0.024),
    "medial head of triceps brachii": (0, "extensors", 0.096, -0.012),
    "brachioradialis": (1, "ridge", 0.242, 0.074),
    "extensor carpi radialis longus": (1, "wrist", 0.187, 0.017),
    "extensor carpi radialis brevis": (1, "wrist", 0.149, 0.012),
    "flexor carpi radialis": (1, "palm", 0.155, 0.024),
    "humeral head of flexor carpi": (1, "palm", 0.14, 0.017),
    "superficial head of pronator": (1, "pronator", 0.132, 0.036),
}


def register(atlas, core, targets, cage, *, right=True, unit=0.1):
    """Retarget from the atlas calibration skin to the posed rest cage."""
    from .tissue_transfer import atlas_parts, read_core, transplant

    source, faces, _, _ = read_core(core, targets)
    if (
        source.shape != cage.shape
        or not np.isfinite(unit)
        or unit <= 0
        or not np.isfinite(cage).all()
    ):
        raise ValueError("Need the matched full-resolution core in bind space")
    edges = np.concatenate([np.column_stack((f, np.roll(f, 1))) for f in faces])
    move = transplant(source, cage * unit, edges)
    out = {}
    for name, x, _, _, tendon in atlas_parts(atlas, tuple(_MAP)):
        label = name.lower()
        if label.endswith(".r" if right else ".l"):
            for k in _MAP:
                if label.startswith(k):
                    if k in out:
                        raise ValueError(f"Ambiguous anatomical label: {k}")
                    out[k] = (move(x) / unit, tendon)
    if len(out) < 4:
        raise ValueError("No matching arm in the registration")
    return out


def _belly(p, points, tendon, axis, length, radius, cap=False):
    # Find a line of pull from the exposed non-tendinous envelope. Keep the
    # resting skin distance independent from the thickness of fat and fascia.
    if points.ndim != 2 or points.shape[1] != 3 or tendon.shape != (len(points),):
        raise ValueError("Each tissue point needs a tendon fraction")
    x = points[tendon < 0.45]
    if len(x) < 8 or not np.isfinite(x).all():
        raise ValueError("Insufficient contractile tissue")
    axial = x @ axis
    radial = x - np.outer(axial, axis)
    extent = np.linalg.norm(radial, axis=1)
    outer = extent > np.quantile(extent, 0.43)
    line = axial[outer] / length
    a, b, c = np.quantile(line, (0.065, 0.5, 0.935))
    if c - a < 0.028:
        raise ValueError("Degenerate belly")
    v = radial[outer]
    mean = _unit(v.mean(0))
    perp = np.cross(axis, mean)
    angle = np.arctan2(v @ perp, v @ mean)
    # A change of surface sector along the bone matters more than the absolute
    # depth of the atlas, especially where the long head crosses the shoulder.
    slope = np.clip(
        np.sum((line - b) * angle) / (np.sum((line - b) ** 2) + 0.02), -1.85, 1.85
    )
    spread = np.median(np.abs(angle - slope * (line - b)))
    sigma = np.clip(0.36 + 0.60 * spread, 0.405, 0.67)
    u = (p @ axis) / length
    start = b + (0.035 if cap else 0.018) * (c - a)
    half = np.maximum(0.08, np.where(u < start, start - a, c - start))
    z = (u - start) / (half * (0.83 if cap else 0.82))
    phase = np.arctan2(p @ perp, p @ mean) - slope * np.clip(u - b, -0.24, 0.24)
    arc = 2 * np.sin(0.5 * phase)
    bulb = np.exp(-0.5 * ((arc / sigma) ** 2 + z * z))
    # A shallower extension towards the distal tendon prevents spherical pads.
    toe = np.exp(-0.5 * ((arc / (0.57 * sigma)) ** 2 + ((z - 1.02) / 0.83) ** 2))
    return radius * (bulb + 0.11 * toe), (a, b, c)


def envelopes(points, tri, edges, weights, joints, parts, *, strength=1.0):
    """Return additive rest and flex channels in the receiving skin's units."""
    from .worn_surface import normals
    from scipy.sparse import coo_matrix

    p, w = np.asarray(points, float), np.asarray(weights, float)
    j = np.asarray(joints, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or w.shape != (len(p), 2)
        or j.shape != (3, 3)
        or not 0 < strength <= 2
        or not np.isfinite(p).all()
        or not np.isfinite(j).all()
        or not np.isfinite(w).all()
        or np.min(np.linalg.norm(np.diff(j, axis=0), axis=1)) < 1e-7
    ):
        raise ValueError("Invalid limb binding")
    ids = np.flatnonzero(w.sum(1) > 0.01)
    if len(ids) < 32 or not parts or any(name not in _MAP for name in parts):
        raise ValueError("Missing coverage or anatomical data")
    n = normals(p, tri)[ids]
    fields = np.zeros((len(ids), 2))
    report = {}
    for k in (0, 1):
        if not any(_MAP[key][0] == k for key in parts):
            continue
        start, end = j[k : k + 2]
        length = np.linalg.norm(end - start)
        axis = (end - start) / length
        x = p[ids] - start
        u = x @ axis / length
        radial = x - np.outer(u, end - start)
        r = np.linalg.norm(radial, axis=1)
        shaft = (w[ids, k] > 0.65) & (u > 0.4) & (u < 0.72)
        if np.count_nonzero(shaft) < 6:
            raise ValueError("No weighted shaft")
        radius = np.median(r[shaft])
        if radius <= length * 1.0e-5:
            raise ValueError("Collapsed shaft")
        facing = np.einsum("ij,ij->i", _unit(radial), n)
        skin = (
            _ease((w[ids, k] - 0.035) / 0.76)
            * _ease((facing + 0.04) / 0.65)
            * _ease((2 * radius - r) / (0.55 * radius))
        )
        skin *= _ease((u + (0.32 if k == 0 else 0.07)) / (0.32 if k == 0 else 0.18))
        skin *= _ease((1.015 - u) / (0.18 if k == 0 else 0.34))
        bands = {}
        for name, (cloud, tendon) in parts.items():
            segment, group, peak, flex = _MAP[name]
            if segment != k:
                continue
            height, span = _belly(
                x, cloud - start, tendon, axis, length, radius, group == "cap"
            )
            if not -0.6 < span[1] < 1.5:
                raise ValueError(f"Muscle outside its limb segment: {name}")
            report[name] = [float(v) for v in span]
            gain = np.column_stack((height * peak, height * flex))
            bands.setdefault(group, []).append(gain)
        # Rounded maximum within a muscle, gentle channels between antagonists.
        groups = {}
        for group, heads in bands.items():
            a = np.stack(heads)
            # Dimensionless weights keep the near-zero cut-off invariant to rig units.
            f = (np.maximum(0, a[:, :, 0]) / radius) ** 2.5
            groups[group] = np.sum(a * f[..., None], axis=0) / np.maximum(
                1.0e-12, f.sum(0)[:, None]
            )
        values = np.stack(list(groups.values()))
        broad = np.maximum(0, values[:, :, 0])
        influence = (broad / radius) ** 2
        effect = np.sum(values * influence[..., None], axis=0) / np.maximum(
            1.0e-12, influence.sum(0)[:, None]
        )
        if len(bands) > 1:
            first, second = np.sort(broad, axis=0)[-2:]
            valley = np.exp(-(((second - first) / (0.055 * radius)) ** 2)) * _ease(
                first / (0.07 * radius)
            )
            effect[:, 0] -= 0.042 * radius * valley
        if k == 0 and "cap" in bands and "flexors" in bands:
            # Clear the axillary transition and bicipital insertion.
            endcap = np.median([v[2] for t, v in report.items() if "deltoid" in t])
            origin = np.median([v[0] for t, v in report.items() if "biceps" in t])
            groove = endcap * 0.47 + origin * 0.53
            toward = _unit(j[2] - end)
            toward = _unit(toward - axis * (toward @ axis))
            front = _unit(radial) @ toward
            edge = np.exp(-0.5 * ((u - groove - 0.052 + 0.06 * front) / 0.054) ** 2)
            effect[:, 0] -= radius * (
                0.086 * edge * _ease((front + 0.44) / 0.66)
                + 0.057 * np.exp(-0.5 * ((u - 0.88) / 0.069) ** 2)
            )
            effect[:, 1] -= (
                radius
                * 0.044
                * np.exp(-0.5 * ((u - 0.84) / 0.094) ** 2)
                * np.maximum(front, 0)
            )
        fields += skin[:, None] * effect
    # Fair the offsets along topology, not across coincident surfaces.
    remap = np.full(len(p), -1)
    remap[ids] = np.arange(len(ids))
    e = remap[edges]
    e = e[np.min(e, axis=1) >= 0]
    dist = np.linalg.norm(p[ids[e[:, 0]]] - p[ids[e[:, 1]]], axis=1)
    a = coo_matrix((1 / np.maximum(dist, 1e-8), e.T), shape=(len(ids),) * 2).tocsr()
    a = a + a.T
    a = a.multiply(1 / np.maximum(1e-9, a.sum(1))).tocsr()
    for _ in range(3):
        fields = 0.48 * fields + 0.52 * (a @ fields)
        n = _unit(0.58 * n + 0.42 * (a @ n))
    out = np.zeros((2, len(p), 3), dtype="f")
    out[:, ids] = (
        fields.T[:, :, None]
        * n[None]
        * strength
        * _ease((w[ids].sum(1) - 0.06) / 0.48)[None, :, None]
    )
    return out[0], out[1], report
