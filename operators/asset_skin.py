"""Continuous carrier fairing, multiscale view consensus and guarded relief."""

import numpy as np
from .reference_fields import bands
from .reference_shape import zbuffer, visibility
from .reference_volume import normals
from .asset_fillet import sheet
from .surface_relief import displace
from .surface_finish import fair


def guarded(p, f, *, mask, direction, **kwargs):
    # Freeze degenerate Boolean slivers. Only nonzero displacements need directions.
    w = np.array(mask, float, copy=True)
    a, b, c = p[f].transpose(1, 0, 2)
    ok = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-13
    w[f[~ok].ravel()] = 0
    bad = np.linalg.norm(direction, axis=1) < 1e-9
    w[bad] = 0
    return displace(
        p,
        f[ok],
        mask=w,
        direction=np.where(bad[:, None], [0.0, 0.0, 1.0], direction),
        **kwargs,
    )


def continuous(p, f, weight, *, chart=None, pitch=None, limit):
    w = np.asarray(weight, float)
    if (
        w.shape != (len(p),)
        or not np.isfinite(w).all()
        or w.min() < 0
        or w.max() > 1
        or limit <= 0
    ):
        raise ValueError("invalid support")
    n = normals(p, f)
    if chart is None:
        active = f[(w[f] > 0).all(axis=1)]
        if not len(active):
            return p.copy()
        q = fair(p, active, weight=w, passes=12)
        delta = ((q - p) * n).sum(1)
    else:
        v = chart
        xy = v.pixels(p) / v.scale
        z = p @ v.axis
        ids = (n @ v.axis > 0.18) & (w > 0.05)
        if not pitch or pitch <= 0 or ids.sum() < 16:
            raise ValueError("not a facing chart")
        h = sheet(xy[ids], z[ids], pitch)
        delta = np.zeros(len(p))
        delta[ids] = h(xy[ids]) - z[ids]
        n = np.broadcast_to(v.axis, p.shape)
    return guarded(
        p,
        f,
        direction=n,
        mask=w,
        gain=delta.clip(0),
        loss=(-delta).clip(0),
        limit=limit,
    )[0]


def consensus(p, n, views, images, proxy, *, radius=10, tolerance=0.026):
    """Two frequency bands. Require sign agreement and at least two cameras."""
    if radius <= 2 or tolerance <= 0 or not views:
        raise ValueError("invalid observation scale")
    total = np.zeros((len(p), 10))
    best = np.zeros(len(p))
    direct = np.zeros_like(p)
    for v, img in zip(views, images, strict=True):
        ids = np.flatnonzero(n @ v.axis > 0.2)
        if not len(ids):
            continue
        q = p[ids]
        depth = zbuffer(*proxy, v)
        w = visibility(q, n[ids], v, depth, tolerance=tolerance)
        take = w > 0.05
        ids, w = ids[take], w[take]
        if not len(ids):
            continue
        _, local, fine, _, trust = bands(img, v.mask, radius)
        raw = v.sample(
            np.dstack([img / 255.0, local - fine, fine, trust]).astype("f"), p[ids]
        )
        c = raw[:, :3]
        # Reduce the influence of highlights that travel with the camera.
        w *= raw[:, 5] * (1 - 0.94 * np.clip((c.min(1) - 0.7) / 0.26, 0, 1))
        use = w > best[ids]
        direct[ids[use]] = c[use]
        best[ids[use]] = w[use]
        d = np.clip(raw[:, 3:5], -0.48, 0.48)
        total[ids] += np.c_[
            w,
            w > 0.055,
            c * w[:, None],
            d * w[:, None],
            abs(d) * w[:, None],
            c.mean(1) ** 2 * w,
        ]
    w, count = total[:, :2].T
    avg = total[:, 2:] / np.maximum(1e-9, w[:, None])
    color = avg[:, :3]
    signed = avg[:, 3:5]
    agreement = abs(signed) / (avg[:, 5:7] + 0.018)
    trust = np.clip((count - 1) / 2, 0, 1) * np.clip(w, 0, 1)
    variation = np.sqrt(np.maximum(0, avg[:, 7] - color.mean(1) ** 2))
    details = signed * agreement * trust[:, None]
    return dict(
        medium=details[:, 0],
        fine=details[:, 1],
        support=trust,
        color=0.64 * color + 0.36 * direct,
        variation=variation,
    )


def relief(p, f, mask, obs, *, scale, amount=1):
    if scale <= 0 or amount < 0:
        raise ValueError("invalid detail scale")
    n = normals(p, f)
    medium, fine = obs["medium"], obs["fine"]
    # Dark troughs and bright shoulders. Limit relief to a few projected pixels.
    delta = amount * scale * (1.9 * np.tanh(3 * medium) + 0.48 * np.tanh(6 * fine))
    result, stats = guarded(
        p,
        f,
        direction=n,
        mask=mask,
        gain=delta.clip(0),
        loss=(-delta).clip(0),
        limit=2.2 * scale,
    )
    change = stats["offset"] / scale
    bend = np.linalg.norm(normals(result, f) - n, axis=1)
    exposure = np.clip(np.maximum(change, 0) * 0.56 + bend * 0.65, 0, 1)
    groove = np.clip(-change * 0.7, 0, 1)
    grain = np.clip(abs(fine) * 4, 0, 1)
    rough = np.clip(
        0.41 - obs["variation"] * 0.92 + groove * 0.17 - exposure * 0.14 + grain * 0.09,
        0.14,
        0.7,
    )
    rgb = np.clip(
        obs["color"] * (1 - 0.29 * groove[:, None]) + 0.14 * exposure[:, None], 0, 1
    )
    fields = dict(
        pigment=rgb**2.2,
        rough=rough,
        wear=exposure,
        grain=grain,
        confidence=obs["support"] * mask,
        relief=stats["offset"],
    )
    return result, fields


def corroborate(p, f, proposal, offset, confidence, *, scale):
    """Commit only relief consistent with independent stereo; retain paint elsewhere."""
    from .asset_intent import adjacency

    if scale <= 0 or any(
        np.shape(a) != (len(p),) or not np.isfinite(a).all()
        for a in (proposal, offset, confidence)
    ):
        raise ValueError("invalid geometric support")
    _, g = adjacency(p, f)
    same = (proposal * offset > 0) & (abs(offset - proposal) <= scale)
    agreement = np.clip(confidence, 0, 1) * same
    for _ in range(3):
        agreement = 0.5 * agreement + 0.5 * (g @ agreement)
    w = np.minimum(agreement, np.clip(confidence, 0, 1)) * same
    # Keep sparse or conflicting matches in shading only.
    w = np.clip((w - 0.35) / 0.65, 0, 1)
    return guarded(
        p,
        f,
        direction=normals(p, f),
        mask=w,
        gain=proposal.clip(0),
        loss=(-proposal).clip(0),
        limit=scale,
    )
