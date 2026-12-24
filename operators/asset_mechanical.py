"""Multiview rim registration and joint hard-surface assembly in orthographic views."""

import numpy as np
import cv2 as cv
from scipy.spatial import cKDTree
from .asset_consensus import surface
from .reference_shape import zbuffer


def rim(f, n):
    front = f[(f < n).all(1)]
    e = np.c_[front.ravel(), np.roll(front, -1, axis=1).ravel()]
    _, idx, count = np.unique(
        np.sort(e, axis=1), axis=0, return_counts=True, return_index=True
    )
    return e[idx[count == 1]]


def features(image):
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    gray = cv.GaussianBlur(gray, (5, 5), 1)
    y, x = np.nonzero(cv.Canny(gray, 18, 48, L2gradient=True))
    g = np.c_[
        cv.Sobel(gray, cv.CV_32F, 1, 0)[y, x], cv.Sobel(gray, cv.CV_32F, 0, 1)[y, x]
    ]
    return cKDTree(np.c_[x, y]), g / np.maximum(
        np.linalg.norm(g, axis=1, keepdims=True), 1e-8
    )


def matches(p, edges, v, field, depth, radius):
    tree, grad = field
    if not tree.n:
        return None
    a, b = p[edges].transpose(1, 0, 2)
    mid = (a + b) / 2
    xy = v.pixels(mid)
    edge = v.pixels(b) - v.pixels(a)
    normal = (
        edge[:, ::-1]
        * [-1, 1]
        / np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-8)
    )
    distance, idx = tree.query(xy, k=min(12, tree.n))
    idx = idx.reshape(len(mid), -1)
    alignment = abs((grad[idx] * normal[:, None]).sum(2))
    cost = distance.reshape(idx.shape) + radius * (1 - alignment)
    j = cost.argmin(1)
    row = np.arange(len(mid))
    chosen = idx[row, j]
    ok = (cost[row, j] < radius) & (alignment[row, j] > 0.79)
    ok &= v.sample(depth, mid, fill=-np.inf) - mid @ v.axis < 3 / v.scale[0]
    ok &= v.sample(v.mask.astype(float), mid) > 0.5
    if ok.sum() < 3:
        return None
    return ok, normal[ok], ((tree.data[chosen] - xy) * normal).sum(1)[ok]


def harden(p, f, v, fit, kind, profile):
    n = len(p) // 2
    xy = v.pixels(p[:n])
    t = fit["thickness"]
    h = p[:n] @ v.axis
    back = p[n:] @ v.axis
    # Recover design thickness before estimating a smooth datum.
    aim = 0.55 * h + 0.45 * (back + t)
    s, _ = surface(xy, aim, np.ones(n), kind=kind, noise=2 / v.scale[0])
    s += np.median(aim - s)
    s = np.maximum(s, back + max(t * 0.72, fit.get("embed", 0) + 0.32 * t))
    ids = rim(f, n)[:, 0]
    dist = cKDTree(xy[ids]).query(xy)[0] / v.scale[0]
    width = max(1.3 * fit.get("step", 4) / v.scale[0], t * 0.4)
    if profile == "ring":
        center = xy[ids].mean(0)
        r = np.linalg.norm(xy - center, axis=1)
        r /= np.median(r[ids])
        s += t * (
            0.54 * np.exp(-(((r - 0.82) / 0.11) ** 2))
            - 0.16 * np.exp(-((r / 0.5) ** 4))
        )
    elif profile == "lip":
        s += t * 0.31 * np.exp(-(((dist - width) / (0.66 * width)) ** 2))
    elif profile != "smooth":
        raise ValueError("unknown edge profile")
    s -= t * 0.14 * np.clip(1 - dist / width, 0, 1)
    out = p.copy()
    out[:n] += (s - h)[:, None] * v.axis
    return out


def solve(root, views, images, specs, parts, *, radius=8, iterations=3):
    """Simultaneous IRLS on per-part affine displacement fields and contact links."""
    if (
        not len(specs) == len(parts)
        or len(images) != len(views)
        or radius <= 0
        or iterations < 1
    ):
        raise ValueError("invalid inputs")
    fields = [features(a) for a in images]
    names = {r["name"]: j for j, r in enumerate(specs)}
    if len(names) != len(parts):
        raise ValueError("duplicate name")
    bases = []
    modes = []
    edges = []
    links = []
    for j, (r, (p, f, uv, info)) in enumerate(zip(specs, parts)):
        v = views[r["view"]]
        n = len(p) // 2
        q = harden(p, f, v, r["fit"], info["surface"], r.get("profile", "smooth"))
        bases.append(q)
        xy = v.pixels(q[:n])
        u = (xy - xy.mean(0)) / np.maximum(np.ptp(xy, axis=0), 1)
        modes.append(np.c_[np.ones(n), u])
        edges.append(rim(f, n))
        parent = r["on"]
        k = -1 if parent == "root" else names[parent]
        if k >= j:
            raise ValueError("parents must precede children")
        if k >= 0:
            near = cKDTree(bases[k][: len(modes[k])]).query(q[n:])[1]
            links.append((j, k, near))
    blocks = len(parts) * 9
    x = np.zeros(blocks)

    def move(j):
        d = modes[j] @ x[j * 9 : j * 9 + 9].reshape(3, 3)
        return bases[j] + np.vstack([d, d])

    world = np.vstack([root[0], *bases])
    offset = len(root[0])
    faces = [root[1]]
    for p, f, _, _ in parts:
        faces.append(f + offset)
        offset += len(p)
    faces = np.vstack(faces)
    buffers = [zbuffer(world, faces, v) for v in views]
    for it in range(iterations):
        H = np.eye(blocks) * 0.28
        rhs = np.zeros(blocks)
        counts = [{} for _ in parts]
        for j, r in enumerate(specs):
            idx = slice(j * 9, j * 9 + 9)
            q = move(j)
            m = modes[j][edges[j]].mean(1)
            axis = views[r["view"]].axis
            for i, v in enumerate(views):
                if v.axis @ axis < 0.34:
                    continue
                match = matches(q, edges[j], v, fields[i], buffers[i], radius)
                if match is None:
                    continue
                ok, normal, residual = match
                counts[j][i] = int(ok.sum())
                A = (m[ok, :, None] * (normal @ v.camera[:, :3])[:, None, :]).reshape(
                    -1, 9
                )
                w = 1 / (1 + (residual / 3) ** 2) / len(m) / v.scale[0] ** 2
                H[idx, idx] += (A.T * w) @ A
                rhs[idx] += (A.T * w) @ (residual + A @ x[idx])
        for j, k, near in links:
            a = np.r_[j * 9 : j * 9 + 9, k * 9 : k * 9 + 9]
            M = np.c_[modes[j], -modes[k][near]]
            H[np.ix_(a, a)] += np.kron(M.T @ M / len(M), np.eye(3)) * 1.4
        x = np.linalg.solve(H, rhs)
        x = np.clip(x, -radius / views[0].scale[0], radius / views[0].scale[0])
        for j, r in enumerate(specs):
            v = views[r["view"]]
            span = np.maximum(1, np.ptp(v.pixels(bases[j]), axis=0))
            block = x[9 * j : 9 * j + 9].reshape(3, 3)
            strain = np.linalg.norm((block[1:] @ v.camera[:, :3].T) / span[:, None])
            block[1:] /= max(1, strain / 0.25)
    out = []
    parents = {"root": root}
    cache = {}
    for j, (r, (p, f, uv, report)) in enumerate(zip(specs, parts)):
        q = move(j)
        n = len(q) // 2
        parent, i = r["on"], r["view"]
        v = views[i]
        if (parent, i) not in cache:
            cache[parent, i] = zbuffer(*parents[parent], v)
        depth = v.sample(cache[parent, i], q[:n], fill=np.nan)
        valid = np.isfinite(depth)
        fit = r["fit"]
        h = depth + fit.get("gap", 0) - fit.get("embed", 0)
        q[n:][valid] += (h[valid] - q[n:][valid] @ v.axis)[:, None] * v.axis
        need = fit.get("embed", 0) + 0.35 * fit["thickness"]
        q[:n] += np.maximum(0, need - (q[:n] - q[n:]) @ v.axis)[:, None] * v.axis
        parents[r["name"]] = q, f
        out.append(
            (
                q,
                f,
                uv,
                dict(
                    report,
                    rim_views=counts[j],
                    contact_samples=int(valid.sum()),
                    rim_motion=float(np.linalg.norm(move(j) - bases[j], axis=1).mean()),
                ),
            )
        )
    return out
