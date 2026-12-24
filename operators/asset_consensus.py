"""Joint RGB evidence, surface model selection and parent-aware relief assembly."""

import numpy as np
from . import asset_parts, asset_rgb
from .reference_volume import normals
from .reference_shape import zbuffer


def surface(xy, z, weight, *, kind="auto", noise):
    """Robust height regression. Barrel is a parabolic cylinder with a fitted axis."""
    if (
        noise <= 0
        or not np.isfinite(noise)
        or len(z) < 6
        or not np.all(np.isfinite(z))
        or not np.all(weight >= 0)
        or not weight.any()
    ):
        raise ValueError("insufficient surface evidence")
    xy = xy - xy.mean(0)
    xy /= max(np.ptp(xy, axis=0).max(), 1e-10)
    x, y = xy.T
    plane = np.c_[np.ones(len(x)), x, y]
    quad = np.c_[plane, x * x, x * y, y * y]

    def regress(A):
        w = weight.copy()
        for _ in range(6):
            s = np.sqrt(w)
            coef = np.linalg.lstsq(A * s[:, None], z * s, rcond=None)[0]
            pred = A @ coef
            e = (pred - z) / noise
            w = weight / np.sqrt(1 + e**2)
        loss = np.average(np.sqrt(1 + e**2) - 1, weights=weight)
        return pred, coef, float(loss)

    q, c, quad_loss = regress(quad)
    a, b, d = c[3:]
    eig, axes = np.linalg.eigh([[a, b / 2], [b / 2, d]])
    u = xy @ axes[:, abs(eig).argmax()]
    candidates = {
        "plane": regress(plane),
        "barrel": regress(np.c_[plane, u * u]),
        "quadratic": (q, c, quad_loss),
    }
    if kind == "auto":
        kind = min(
            candidates,
            key=lambda k: candidates[k][2]
            + dict(plane=0, barrel=0.09, quadratic=0.16)[k],
        )
    if kind not in candidates:
        raise ValueError("unknown surface")
    return candidates[kind][0], kind


def rebuild(root, views, images, specs, masks, *, ring, limit):
    """Combine stereo on the visible assembly with shape priors and a conformal back."""
    if (
        limit <= 0
        or not 6 <= ring <= len(views)
        or len(images) != len(views)
        or not specs
    ):
        raise ValueError("invalid calibrated assembly")
    patches = list(asset_parts.assemble(*root, views, specs, masks))
    points, faces = [root[0]], [root[1]]
    offset = len(points[0])
    for p, f, _, _ in patches:
        n = len(p) // 2
        points.append(p[:n])
        faces.append(f[(f < n).all(1)] + offset)
        offset += n
    p, f = np.vstack(points), np.vstack(faces)
    shift, confidence = asset_rgb.stereo_offsets(p, f, views, images, ring, limit=limit)
    corrected = p + normals(p, f) * (shift * confidence)[:, None]
    parts = {"root": root}
    depth = {}
    start = len(root[0])
    output = []
    for rule, (q, t, uv, _) in zip(specs, patches, strict=True):
        name, parent, i = rule["name"], rule["on"], rule["view"]
        v = views[i]
        n = len(q) // 2
        sl = slice(start, start + n)
        start += n
        if (parent, i) not in depth:
            depth[parent, i] = zbuffer(*parts[parent], v)
        xy = v.pixels(q[:n])
        x, y = np.rint(xy).astype(int).T
        z = depth[parent, i][y, x]
        ok = np.isfinite(z)
        if ok.sum() < 3:
            raise ValueError("lost parent")
        fit = rule["fit"]
        thickness = fit["thickness"]
        embed = fit.get("embed", 0)
        gap = fit.get("gap", 0)
        back = np.where(ok, z + gap - embed, q[n:] @ v.axis)
        delta = back + thickness - q[:n] @ v.axis
        target = corrected[sl] @ v.axis + delta
        w = (0.35 + confidence[sl]) * np.where(ok, 1, 0.05)
        smooth, kind = surface(
            xy, target, w, kind=rule.get("surface", "auto"), noise=2 / v.scale[0]
        )
        # Maintain positive wall thickness and leave clearance over the parent.
        h = np.clip(
            smooth,
            back + max(0.32 * thickness, embed + 0.08 * thickness),
            back + 2.4 * thickness,
        )
        q = q.copy()
        q[:n] += (h - q[:n] @ v.axis)[:, None] * v.axis
        q[n:] += (back - q[n:] @ v.axis)[:, None] * v.axis
        parts[name] = q, t
        report = dict(
            surface=kind,
            stereo_samples=int((confidence[sl] > 0.01).sum()),
            samples=n,
            supported=int(ok.sum()),
            clamped=int((h != smooth).sum()),
            mean_change=float(abs(h - p[sl] @ v.axis).mean()),
        )
        output.append((q, t, uv, report))
    return output


def atlas(root, parts, views, images, *, size=1024):
    """Pack front charts, retain carrier as occluder, use shared RGB lighting inversion."""
    cols = int(np.ceil(np.sqrt(len(parts))))
    points, faces = [root[0]], [root[1]]
    charts = [np.full((*root[1].shape, 2), -1.0)]
    offset = len(points[0])
    packed = []
    for i, (p, f, uv, _) in enumerate(parts):
        n = len(p) // 2
        face = f[(f < n).all(1)]
        scale = max(np.ptp(uv, axis=0))
        if not scale > 0:
            raise ValueError("degenerate chart")
        local = (uv - (uv.max(0) + uv.min(0)) / 2) * 0.92 / scale + 0.5
        mapped = (local + [i % cols, i // cols]) / cols
        packed.append(mapped)
        points.append(p[:n])
        faces.append(face + offset)
        charts.append(mapped[face])
        offset += n
    maps, stats = asset_rgb.shading(
        np.vstack(points), np.vstack(faces), np.vstack(charts), views, images, size=size
    )
    return packed, maps, stats
