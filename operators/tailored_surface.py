"""Sample dimensioned garment sections. All applied details follow the same surface."""

from math import pi, sin, cos


def profile(rows):
    """Cubic Hermite interpolation on nonuniform stations, limited at extrema."""
    if (
        len(rows) < 2
        or len(set(map(len, rows))) != 1
        or any(a[0] >= b[0] for a, b in zip(rows, rows[1:]))
    ):
        raise ValueError(
            "Expected distinct ascending stations with matching dimensions"
        )
    slopes = [
        [(y - x) / (b[0] - a[0]) for x, y in zip(a[1:], b[1:])]
        for a, b in zip(rows, rows[1:])
    ]
    deriv = (
        [slopes[0]]
        + [
            [
                2 * left * r / (left + r) if left * r > 0 else 0.0
                for left, r in zip(a, b)
            ]
            for a, b in zip(slopes, slopes[1:])
        ]
        + [slopes[-1]]
    )

    def sample(z):
        i = 0
        while i < len(rows) - 2 and z > rows[i + 1][0]:
            i += 1
        a, b = rows[i : i + 2]
        h = b[0] - a[0]
        t = min(1.0, max(0.0, (z - a[0]) / h))
        return tuple(
            x
            + (y - x) * t * t * (3 - 2 * t)
            + h * t * (1 - t) * ((1 - t) * left - t * r)
            for x, y, left, r in zip(a[1:], b[1:], deriv[i], deriv[i + 1])
        )

    return sample


def sweep(rows, wrinkle=None):
    """Station, center xyz, lateral and depth radii. Wrinkle returns radial and axial offsets."""
    sample = profile(rows)

    def point(u, v):
        a = 2 * pi * u
        x, y, z, r, s = sample(v)
        dr, dz = wrinkle(a, v) if wrinkle else (0, 0)
        return x + (r + dr) * sin(a), y - (s + dr) * cos(a), z + dz

    return point


def ribbon(surface, start, end):
    """Edges in parent UV, including across cyclic seams."""

    def point(u, v):
        a, b = start(v), end(v)
        return surface(a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]))

    return point


def tension_panel(points, folds, closed=True):
    """Reconstruct section envelopes, then add finite, tapered compression folds.

    Each fold spans a fraction of the circumference. Its entries are height,
    azimuth (radians), angular span, slope, vertical sigma and signed amplitude.
    The input is a grid of horizontal rings in the dressed coordinate system.
    """
    import numpy as np
    p = np.array(points, dtype=float, copy=True)
    if p.ndim != 3 or p.shape[2] != 3 or p.shape[1] < 8:
        raise ValueError("Expected a panel grid")
    z = p[:, :, 2]
    if closed:
        a = np.arange(p.shape[1])*2*np.pi/p.shape[1]
        basis = np.array([np.ones_like(a),np.sin(a),np.cos(a)]).T
        p[:,:,:2] = np.einsum('ij,kjl->kil', basis@np.linalg.pinv(basis),p[:,:,:2])
        d = p[:,:,:2]-p[:,:,:2].mean(1,keepdims=True)
        a = a[None]
    else:
        # Keep zipper endpoints and average over a physical window along the cut.
        d = p[:,:,:2].copy()
        a = np.arctan2(d[:,:,0],-d[:,:,1])
    d = d / np.maximum(np.linalg.norm(d, axis=2,keepdims=True),1e-9)
    filtered = p[:,:,:2].copy()
    for j in range(len(z)):
        dist = z[:,0]-z[j,0]
        w = np.exp(-.5*(dist/.012)**2)
        m = np.stack([np.ones_like(dist),dist],1)
        coeff = np.linalg.pinv(m.T@(w[:,None]*m))[0]@m.T*w
        filtered[j] = (coeff[:,None,None]*p[:,:,:2]).sum(0)
    p[:,:,:2] = filtered
    for level, center, span, slope, sigma, strength in folds:
        if min(span, sigma)<=0:
            raise ValueError("Positive fold widths required")
        angle = np.arctan2(np.sin(a-center), np.cos(a-center))
        y = (z-level-slope*angle)/sigma
        delta = strength*np.exp(-.5*((angle/span)**2+y**2))*(1-y*y)
        p[:,:,:2] += d*delta[:,:,None]
    return p
