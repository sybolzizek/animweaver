"""Conservative radial clearance for closed, upright garment panels."""

import numpy as np


def circumference_excess(before, after, *, allowance=0.0):
    """Remaining extra length per frame and longitudinal row, in mesh units.
    allowance is a scalar or broadcastable per-ring length. Measures a change
    across a processing step, not material strain relative to a cutting pattern.
    """
    a, b = np.asarray(before, float), np.asarray(after, float)
    if (
        a.shape != b.shape
        or a.ndim != 4
        or a.shape[1] < 3
        or a.shape[3] != 3
        or not all(np.isfinite(x).all() for x in (a, b, allowance))
        or np.any(np.asarray(allowance) < 0)
    ):
        raise ValueError("Invalid ring caches or allowance")

    def length(q):
        return np.linalg.norm(q - np.roll(q, 1, 1), axis=-1).sum(1)

    extra = length(b) - length(a)
    return np.maximum(0, extra - np.broadcast_to(allowance, extra.shape))


def shell_clearance(
    grid,
    supports,
    *,
    gap=0.009,
    band=0.028,
    smooth_steps=12,
    redistribute=False,
    local_height=False,
):
    """Project periodic rings against evaluated inner meshes, preserving tangential motion.

    grid is T x around x along x 3, Z up. Supports are a list of static Nx3 or
    animated TxNx3 surface samples, all in the same frame as grid. Use only for
    nested, roughly star-shaped sections. This is a final clearance pass after CCD.
    It does not handle open fronts, self contact or inverted cloth.
    local_height filters obstacles by the height of adjacent angular sectors.
    This avoids lifting the entire hem to clear a single raised knee.
    With redistribute, use slack on unconstrained arcs to recover ring length
    up to the radial lower bound. Infeasible rings prioritize clearance.
    """
    x = np.asarray(grid, float)
    if (
        x.ndim != 4
        or x.shape[1] < 8
        or x.shape[2] < 2
        or x.shape[3] != 3
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite([gap, band]).all()
        or gap < 0
        or band <= 0
        or not isinstance(smooth_steps, int)
        or smooth_steps < 0
    ):
        raise ValueError("Invalid shell or clearance")
    frames, n, m, _ = x.shape
    surfaces = []
    for surf in supports:
        s = np.asarray(surf, float)
        if (
            s.ndim not in (2, 3)
            or s.shape[-1] != 3
            or not s.size
            or not np.isfinite(s).all()
        ):
            raise ValueError("Invalid support")
        surfaces.append(np.broadcast_to(s, (frames, *s.shape[-2:])))
    if not surfaces:
        raise ValueError("Missing support")
    center = x[:, :, :, :2].mean(1)
    delta = x[:, :, :, :2] - center[:, None]
    radius = np.linalg.norm(delta, axis=3)
    if np.min(radius) < 1.0e-9:
        raise ValueError("Degenerate section")
    direction = delta / radius[:, :, :, None]
    step = 2 * np.pi / n
    bins = (
        np.rint(np.arctan2(direction[..., 1], direction[..., 0]) / step).astype(int) % n
    )
    bound = np.zeros_like(radius)
    for t in range(frames):
        cloud = np.concatenate([s[t] for s in surfaces])
        cloud = cloud[np.argsort(cloud[:, 2])]
        z = cloud[:, 2]
        for j in range(m):
            heights = x[t, :, j, 2]
            a = np.searchsorted(z, heights.min() - band)
            b = np.searchsorted(z, heights.max() + band, side="right")
            if a == b:
                continue
            xy = cloud[a:b, :2] - center[t, j]
            az = np.rint(np.arctan2(xy[:, 1], xy[:, 0]) / step).astype(int) % n
            maximum = np.zeros(n)
            distances = np.linalg.norm(xy, axis=1)
            if local_height:
                sectors = bins[t, :, j]
                lower = np.full(n, np.inf)
                upper = np.full(n, -np.inf)
                np.minimum.at(lower, sectors, heights)
                np.maximum.at(upper, sectors, heights)
                lo = np.minimum.reduce([np.roll(lower, k) for k in range(-2, 3)])
                hi = np.maximum.reduce([np.roll(upper, k) for k in range(-2, 3)])
                keep = (z[a:b] >= lo[az] - band) & (z[a:b] <= hi[az] + band)
                az, distances = az[keep], distances[keep]
            np.maximum.at(maximum, az, distances)
            thick = np.maximum.reduce([np.roll(maximum, k) for k in range(-2, 3)])
            bound[t, :, j] = thick[bins[t, :, j]] + gap
    # Spread tension away from active contact without undoing the clearance.
    shift = np.maximum(bound - radius, 0)
    for _ in range(smooth_steps):
        around = np.roll(shift, 1, 1) + np.roll(shift, -1, 1)
        along = np.pad(shift, ((0, 0), (0, 0), (1, 1)), mode="edge")
        shift = np.maximum(shift, (around + along[:, :, 2:] + along[:, :, :-2]) * 0.25)
    for _ in range(3):
        shift[1:-1] = np.maximum(shift[1:-1], 0.5 * (shift[:-2] + shift[2:]))
    out = x.copy()
    out[:, :, :, :2] += shift[:, :, :, None] * direction
    if redistribute:

        def perimeter(y):
            return np.linalg.norm(np.roll(y, 1, axis=1) - y, axis=3).sum(1)

        goal = perimeter(x)
        room = np.clip(radius + shift - bound, 0, 0.035)
        # Ease back gradually at the boundaries of free arcs.
        room = room * np.clip(room / 0.022, 0, 1)
        lo = np.zeros_like(goal)
        hi = np.ones_like(goal)
        trial = out.copy()
        for _ in range(12):
            t = (lo + hi) * 0.5
            trial[..., :2] = (
                out[..., :2] - (room * t[:, None, :])[..., None] * direction
            )
            long = perimeter(trial) > goal
            lo = np.where(long, t, lo)
            hi = np.where(long, hi, t)
        out[..., :2] -= (room * lo[:, None, :])[..., None] * direction
    return out


def section_envelope(
    samples,
    center,
    heights,
    radii,
    *,
    gap,
    bandwidth,
    steps=12,
    persistence=0.52,
    relax=5,
    tolerance=0.00012,
):
    """Measure animated collar/cuff sections in their co-moving Z-up frame.

    samples yields local Nx3 skin vertices for each frame. heights and radii
    are longitudinal x around. Expansion follows contact immediately while
    release is damped. Returns frame x longitudinal x around radii.
    """
    from .moving_panels import ring_clearance

    h = np.asarray(heights, float)
    r = np.broadcast_to(np.asarray(radii, float), h.shape)
    if (
        h.ndim != 2
        or min(h.shape) < 2
        or h.shape[1] < 3
        or not 0 <= persistence < 1
        or not isinstance(relax, int)
        or relax < 0
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("Invalid section grid or release")
    out = []
    for vertices in samples:
        section = np.stack(
            [
                ring_clearance(
                    vertices,
                    center,
                    level,
                    minimum,
                    gap=gap,
                    bandwidth=bandwidth,
                    steps=steps,
                )
                for level, minimum in zip(h, r)
            ]
        )
        for _ in range(relax):
            section[1:-1] = np.maximum(
                section[1:-1], (section[:-2] + section[2:]) * 0.5 - tolerance
            )
        if out:
            section += persistence * np.maximum(out[-1] - section, 0.0)
        out.append(section)
    if not out:
        raise ValueError("Missing skin samples")
    return np.stack(out)
