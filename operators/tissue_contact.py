"""Neighbour pressure on animated muscle sections, and capped joint volume modes."""

import numpy as np


def pack(lines, sources):
    """Symmetric positional contact between moving belly samples, relative to rest overlap."""
    from scipy.spatial import cKDTree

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


def _caps(faces):
    """Compile boundary components once for all frames, without a sparse library."""
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    _, ix, n = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    border = edges[ix[n == 1]]
    if not len(border):
        return []
    ids, reverse = np.unique(border, return_inverse=True)
    i, j = reverse.reshape(-1, 2).T
    label = np.arange(len(ids))
    while True:
        parent = label.copy()
        np.minimum.at(parent, label[i], label[j])
        np.minimum.at(parent, label[j], label[i])
        parent = parent[parent]
        if np.array_equal(parent, label):
            break
        label = parent
    return [border[label[i] == k].T for k in np.unique(label[i])]


def capped_volume(points, faces, *, caps=None):
    """Close each open ring independently using its material centroid."""

    def signed(a, b, c):
        return np.einsum("tij,tij->t", a, np.cross(b, c)) / 6

    p = points - points.mean(1, keepdims=True)
    vol = signed(*(p[:, i] for i in faces.T))
    for a, b in _caps(faces) if caps is None else caps:
        vol += signed(p[:, b], p[:, a], p[:, a].mean(1, keepdims=True))
    return vol


class TrunkResponse:
    """Pose-space tissue approximation on an upright, matched skin in metres.

    Z up, -Y forward, outward winding. Supply (sole_z, crown_z) as stature
    for a cropped body. The optional vertex mask attenuates the anatomical
    envelope, e.g. to exclude the arms or protect a head seam. The material
    patches and fibre directions are fixed in rest space, even in inversions.
    The three volume readings use centroid caps, not closed internal organs.
    """

    names = ("shoulder_neck", "chest", "abdomen")

    def __init__(self, rest, faces, *, mask=None, stature=None):
        from .surface_fields import field_range as ramp
        from .surface_finish import triangles

        p = np.array(rest, float, copy=True)
        tri = triangles(faces).astype(np.intp)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or not np.isfinite(p).all()
            or not len(tri)
            or tri.min() < 0
            or tri.max() >= len(p)
        ):
            raise ValueError(
                "Expected a finite rest skin and indexed triangles or quads"
            )
        weight = np.ones(len(p)) if mask is None else np.asarray(mask, float)
        if (
            weight.shape != (len(p),)
            or not np.isfinite(weight).all()
            or weight.min() < 0
            or weight.max() > 1
        ):
            raise ValueError("Expected one zero-to-one weight per vertex")
        used = np.unique(tri)
        low, high = (p[used, 2].min(), p[used, 2].max()) if stature is None else stature
        if not np.isfinite([low, high]).all() or high <= low:
            raise ValueError("Expected increasing sole and crown heights")
        self.height = high - low
        z = (p[:, 2] - low) / self.height
        middle = used[(z[used] > 0.53) & (z[used] < 0.83)]
        if not len(middle):
            raise ValueError("No trunk in the supplied stature range")
        x = (p[:, 0] - np.median(p[middle, 0])) / self.height
        # Overlap load paths across the costal margin and clavicle.
        shoulder = ramp(z, 0.745, 0.815)
        rib = ramp(z, 0.635, 0.715)
        width = 0.092 + 0.045 * shoulder
        support = (
            ramp(z, 0.49, 0.56)
            * ramp(z, 0.88, 0.835)
            * ramp(abs(x), width + 0.026, width)
        )
        fields = np.column_stack((shoulder, rib - shoulder, 1 - rib))
        # Attenuate after the pressure fit. Fitting against the artist mask
        # would increase pressure to cancel intermediate weights.
        self.mask = weight.copy()
        self.modes = fields * support[:, None]
        self.rest = p
        self.tri = tri[(support[tri] > 0).any(1)]
        self.patches = []
        for w in fields.T:
            f = self.tri[(support * w)[self.tri].mean(1) > 0.25]
            ids, local = np.unique(f, return_inverse=True)
            local = local.reshape(-1, 3)
            self.patches.append((ids, local, _caps(local)))
        self.reference = self._volume(p)
        # Project axial directions into triangle material coordinates. The
        # sternum-to-arm pectoral fan and neck-to-shoulder fibres differ in
        # slope. Abdominal fibres turn obliquely towards the flanks.
        side = np.tanh(x / 0.028)
        lateral = side * (rib - 1.85 * shoulder + (1 - rib) * ramp(abs(x), 0.02, 0.09))
        vertical = 1 - rib + shoulder + (rib - shoulder) * (0.77 - z) / 0.12
        axis = np.column_stack((lateral, np.zeros(len(p)), vertical))[self.tri].mean(1)
        a, b, c = p[self.tri].transpose(1, 0, 2)
        u, v = b - a, c - a
        n = np.cross(u, v)
        self.area = np.linalg.norm(n, axis=1)
        # Barycentric coefficients, normalized by the rest fibre length.
        s = (axis * np.cross(v, n)).sum(1)
        t = (axis * np.cross(n, u)).sum(1)
        length = np.linalg.norm(s[:, None] * u + t[:, None] * v, axis=1)
        self.axial = length > 1.0e-3 * self.area**2
        self.fibre = np.column_stack((s, t)) / np.maximum(length[:, None], 1.0e-30)
        self.mass = np.maximum(
            1.0e-16,
            np.bincount(self.tri.ravel(), self.area.repeat(3), minlength=len(p)),
        )

    def _volume(self, p):
        return np.array(
            [
                capped_volume(p[None, ids], f, caps=caps)[0] if len(ids) else 0.0
                for ids, f, caps in self.patches
            ]
        )

    def _response(self, p):
        a, b, c = p[self.tri].transpose(1, 0, 2)
        u, v = b - a, c - a
        s, t = self.fibre.T
        length = np.linalg.norm(s[:, None] * u + t[:, None] * v, axis=1)
        area = np.linalg.norm(np.cross(u, v), axis=1)
        ratio = np.sqrt(area / np.maximum(self.area, 1.0e-16))
        # Constant-volume cylinder law, blended with isotropic area strain
        # where the axial projection is unreliable.
        stretch = np.where(self.axial, 0.75 * length + 0.25 * ratio, ratio)
        radial = np.clip(1 / np.sqrt(np.maximum(0.1, stretch)) - 1, -0.25, 0.25)

        def scatter(x):
            return (
                np.bincount(
                    self.tri.ravel(), (x * self.area).repeat(3), minlength=len(p)
                )
                / self.mass
            )

        field = scatter(radial)
        for _ in range(3):
            field = scatter(field[self.tri].mean(1))
        return field * (0.018 * self.height), area

    def __call__(self, posed, *, limit=0.008, strength=1.0):
        """Return corrected coordinates and signed fractional volume errors.

        The guard compares against the input pose, so a rigid rotation is
        never a flip. It does not repair pre-existing skin intersections.
        """
        from .surface_relief import displace
        from .worn_surface import normals

        p = np.asarray(posed, float)
        if (
            p.shape != self.rest.shape
            or not np.isfinite(p).all()
            or not np.isfinite([limit, strength]).all()
            or limit < 0
            or not 0 <= strength <= 1
        ):
            raise ValueError(
                "Expected matching pose, nonnegative limit and unit strength"
            )
        local, area = self._response(p)
        valid = (self.area > 1.0e-14) & (area > 1.0e-14)
        tri = self.tri[valid]
        w = self.modes.copy()
        w[self.tri[~valid]] = 0
        n = normals(p, tri)
        missing = np.linalg.norm(n, axis=1) < 1.0e-9
        w[missing] = 0
        n[missing] = [0, 0, 1]
        before = self._volume(p)
        # Fit coupled region pressures after accounting for the local bulge.
        # Fall back to fibre strain alone for flat or inverted patches.
        usable = (abs(self.reference) > self.height**3 * 1.0e-6) & (
            self.reference * before > 0
        )
        base = p + n * (local * w.sum(1))[:, None]
        volume = self._volume(base)
        eps = 1.0e-4
        jac = np.column_stack(
            [
                (self._volume(base + n * (eps * mode[:, None])) - volume) / eps
                for mode in w.T
            ]
        )
        pressure = np.zeros(3)
        if usable.any():
            pressure = np.linalg.lstsq(
                jac[usable], (self.reference - volume)[usable], rcond=1.0e-3
            )[0]
        delta = (
            strength
            * self.mask
            * (w * np.clip(local[:, None] + pressure, -limit, limit)).sum(1)
        )
        delta[abs(delta) < 1.0e-12] = 0
        result = p.copy()
        if delta.any():
            result, _ = displace(
                p,
                tri,
                direction=n,
                gain=delta.clip(min=0),
                loss=(-delta).clip(min=0),
                min_ratio=0.2,
            )
        after = self._volume(result)
        a, b, c = p[tri].transpose(1, 0, 2)
        d, e, f = result[tri].transpose(1, 0, 2)
        alignment = (np.cross(b - a, c - a) * np.cross(e - d, f - d)).sum(1) / area[
            valid
        ] ** 2
        travel = np.linalg.norm(result - p, axis=1) * 1000
        regions = {}
        for j, name in enumerate(self.names):
            regions[name] = dict(
                before=float(before[j] / self.reference[j] - 1) if usable[j] else None,
                after=float(after[j] / self.reference[j] - 1) if usable[j] else None,
                peak_mm=float(travel[w[:, j] > 0].max(initial=0)),
            )
        return result, dict(
            peak_mm=float(travel.max()),
            flips=int((alignment <= 0).sum()),
            min_area_ratio=float(alignment.min()) if len(alignment) else 1.0,
            regions=regions,
        )


def trunk_response(
    rest, posed, faces, *, mask=None, stature=None, limit=0.008, strength=1.0
):
    """Single-frame shortcut. Reuse TrunkResponse for animation."""
    return TrunkResponse(rest, faces, mask=mask, stature=stature)(
        posed, limit=limit, strength=strength
    )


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
