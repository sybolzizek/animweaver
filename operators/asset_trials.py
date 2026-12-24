"""Region-specific turntable lofts and visible-part render feedback."""

import numpy as np
import cv2 as cv
from scipy.ndimage import gaussian_filter1d
from .freeform import loft
from .surface_edit.triangle_feedback import raster
from .asset_whole import register


def recover(points, spec, views, *, samples=15, res=52):
    """Intersect foreground scanlines inside calibrated component windows.
    Estimate centroid, principal axes and support of each surviving section."""
    lo, hi = points.min(0), points.max(0)
    for i, box in spec["windows"].items():
        v = views[int(i)]
        for j, row in enumerate(v.camera):
            axis = np.argmax(abs(row[:3]))
            if np.count_nonzero(abs(row[:3]) > 1e-6) != 1:
                continue
            ends = sorted((np.array(box[j::2]) - row[3]) / row[axis])
            lo[axis] = min(lo[axis], ends[0])
            hi[axis] = max(hi[axis], ends[1])
    x, y = np.meshgrid(
        *(np.linspace(low, high, res) for low, high in zip(lo[:2], hi[:2]))
    )
    grid = np.c_[x.ravel(), y.ravel(), np.ones(x.size)]
    sections = []
    directions = np.arange(12) * np.pi / 6
    basis = np.c_[np.cos(directions), np.sin(directions)]
    for z in np.linspace(lo[2], hi[2], samples):
        grid[:, 2] = z
        hits = np.zeros(len(grid), int)
        for v in views:
            u, w = np.rint(v.pixels(grid)).astype(int).T
            inside = (u >= 0) & (u < v.mask.shape[1]) & (w >= 0) & (w < v.mask.shape[0])
            hits[inside] += v.mask[w[inside], u[inside]]
        ok = hits >= len(views) - 1
        if ok.sum() < 18:
            continue
        cloud = grid[ok, :2]
        # Suppress unrelated islands where two parts share a window.
        n, labels, stats, _ = cv.connectedComponentsWithStats(
            ok.reshape(res, res).astype("uint8")
        )
        if n > 2:
            cloud = grid[labels.ravel() == 1 + stats[1:, 4].argmax(), :2]
        if len(cloud) < 12:
            continue
        c = cloud.mean(0)
        q = cloud - c
        eig, axes = np.linalg.eigh(q.T @ q / len(q))
        if eig.min() < 1e-10:
            continue
        metric = (axes * (4 * eig) ** -1) @ axes.T
        r = 1 / np.sqrt((basis @ metric * basis).sum(1))
        hull = cv.convexHull(q.astype("f")).reshape(-1, 2)
        e = np.roll(hull, -1, axis=0) - hull
        normals = e[:, ::-1] * [1, -1]
        limit = np.min(
            ((normals * hull).sum(1)[:, None]) / np.maximum(normals @ basis.T, 1e-10),
            axis=0,
        )
        sections.append((z, c, r, limit))
    if len(sections) < 4 or sections[-1][0] - sections[0][0] < 0.65 * (hi[2] - lo[2]):
        return {}
    z, c, r, limit = map(np.array, zip(*sections))
    out = {}
    for name, radii in [("ellipse", r), ("support", limit)]:
        rings = c[:, None, :] + basis * radii[:, :, None]
        rings = gaussian_filter1d(rings, 0.82, axis=0, mode="nearest")
        out[name] = loft(
            np.dstack((rings, np.broadcast_to(z[:, None], r.shape))), cap=True
        )
    return out


def candidates(parts, faces, specs, groups, views, images):
    variants = {"prior": (parts, faces)}
    for name in ("ellipse", "support"):
        variants[name] = (parts.copy(), faces.copy())
    for k, s in specs.items():
        if s.get("axis") and not s.get("bridge"):
            continue
        if s.get("wrap") or s.get("studs") or s.get("thin"):
            continue
        for name, (p, f) in recover(parts[k], s, views).items():
            variants[name][0][k] = p
            variants[name][1][k] = f
    for name, (p, f) in variants.items():
        if name == "prior":
            continue
        m, _ = register(p, views, images, groups=groups, radius=3)
        for k, q in p.items():
            t = m[groups[k]]
            p[k] = q @ t[:3, :3].T + t[:3, 3]
    return variants


def ownership(parts, faces, v):
    triangles = []
    labels = []
    offset = 0
    for i, (k, p) in enumerate(parts.items()):
        for poly in faces[k]:
            for j in range(1, len(poly) - 1):
                triangles.append(
                    [offset + poly[0], offset + poly[j], offset + poly[j + 1]]
                )
                labels.append(i)
        offset += len(p)
    xy, ix, _ = raster(
        np.vstack(list(parts.values())),
        np.array(triangles),
        np.vstack([v.camera, [0, 0, 0, 1]]),
        v.mask.shape,
    )
    out = np.full(v.mask.shape, -1, int)
    out[xy[:, 1], xy[:, 0]] = np.asarray(labels)[ix]
    return out


def feedback(
    variants, frames, reference, views, colors, *, baseline="prior", gain=0.025
):
    """Compare actual renders on identical unions of visible component pixels."""
    from .surface_edit.render_gate import rendered_errors

    keys = list(variants[baseline][0])
    if any(list(p) != keys for p, f in variants.values()):
        raise ValueError("unaligned parts")
    scores = {k: {tag: [] for tag in variants} for k in keys}
    corrections = {k: {tag: [] for tag in variants} for k in keys}
    for i, ref in reference.items():
        owners = {tag: ownership(p, f, views[i]) for tag, (p, f) in variants.items()}
        union = np.stack(list(owners.values()))
        gray = cv.cvtColor(ref, cv.COLOR_RGB2GRAY)
        for j, k in enumerate(keys):
            mask = (union == j).any(0).astype("uint8")
            if mask.sum() < 24:
                continue
            mask = cv.dilate(mask, np.ones((7, 7), "uint8"))
            x, y, w, h = cv.boundingRect(mask)
            region = np.s_[y : y + h, x : x + w]
            support = mask[region]
            for tag, owner in owners.items():
                im = frames[tag][i][region]
                rgb = np.abs(im.astype(float) - ref[region]).mean(2) / 255
                err = rendered_errors(
                    gray[region], cv.cvtColor(im, cv.COLOR_RGB2GRAY), {"local": support}
                )["local"]
                fg = views[i].mask[region]
                mismatch = (owner[region] >= 0) != fg
                scores[k][tag].append(
                    float(err + np.average(rgb + 1.5 * mismatch, weights=support))
                )
                inside = (
                    cv.erode(
                        (owner[region] == j).astype("uint8"), np.ones((5, 5), "uint8")
                    ).astype(bool)
                    & fg
                )
                if inside.sum() > 20:
                    ratio = (ref[region][inside].astype(float) + 12) / (
                        im[inside].astype(float) + 12
                    )
                    corrections[k][tag].append(np.median(ratio, axis=0))
    p = {}
    f = {}
    palette = {}
    report = {}
    for k in keys:
        avg = {t: float(np.mean(a)) for t, a in scores[k].items() if a}
        winner = min(avg, key=avg.get) if avg else baseline
        if len(scores[k][baseline]) < 2 or avg[winner] >= avg[baseline] * (1 - gain):
            winner = baseline
        if winner != baseline:
            # Adjacent parts also changed in each trial. Do not credit an
            # unchanged template or a gain smaller than its sampling error.
            diff = np.subtract(scores[k][baseline], scores[k][winner])
            if variants[winner][1][k] == variants[baseline][1][
                k
            ] or diff.mean() <= diff.std(ddof=1) / np.sqrt(len(diff)):
                winner = baseline
        pts, polys = variants[winner]
        p[k] = pts[k]
        f[k] = polys[k]
        ratios = corrections[k][winner]
        factor = (
            np.clip(np.median(ratios, axis=0) ** 1.65, 0.69, 1.32)
            if len(ratios) >= 2
            else np.ones(3)
        )
        palette[k] = np.clip(np.asarray(colors[k]) * factor, 0, 1).tolist()
        report[k] = dict(
            choice=winner,
            loss=avg,
            views=len(scores[k][winner]),
            color_factor=factor.tolist(),
        )
    return p, f, palette, report
