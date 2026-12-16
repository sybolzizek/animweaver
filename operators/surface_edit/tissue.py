"""Signed section profiles and directed soft-tissue approximations in local units."""

import numpy as np


def section(x, y, line, knots, taper=0.2):
    """Sample a signed cross section along a graph y=f(x), fading at both ends."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    a, k = np.asarray(line, float), np.asarray(knots, float)
    for q in (a, k):
        if (
            q.ndim != 2
            or q.shape[1] != 2
            or len(q) < 2
            or not np.isfinite(q).all()
            or np.any(np.diff(q[:, 0]) <= 0)
        ):
            raise ValueError("Expected ordered finite coordinate/value pairs")
    if not 0 < taper <= 0.5 or k[0, 1] != 0 or k[-1, 1] != 0:
        raise ValueError("Invalid taper or nonzero boundary")

    def ease(t):
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    center = np.interp(x, *a.T)
    u = (x - a[0, 0]) / (a[-1, 0] - a[0, 0])
    z = y - center
    i = np.clip(np.searchsorted(k[:, 0], z) - 1, 0, len(k) - 2)
    v = ease((z - k[i, 0]) / (k[i + 1, 0] - k[i, 0]))
    return ((1 - v) * k[i, 1] + v * k[i + 1, 1]) * ease(np.minimum(u, 1 - u) / taper)


def contract(points, origin, axis, normal, radii, amount):
    """Local shortening with transverse expansion. Returns displacement and activation.

    Centerline stretches multiply to one for constant activation. Feathered
    boundaries do not enforce volume preservation or tissue mechanics.
    """
    p = np.asarray(points, float)
    a, n, r, c = [np.asarray(v, float) for v in (axis, normal, radii, origin)]
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or any(v.shape != (3,) or not np.isfinite(v).all() for v in (a, n, r, c))
        or np.any(r <= 0)
        or not 0 <= amount < 1
    ):
        raise ValueError("Invalid contraction")

    def unit(v):
        length = np.linalg.norm(v)
        if length < 1e-9:
            raise ValueError("Degenerate local frame")
        return v / length

    a = unit(a)
    n = unit(n - a * np.dot(a, n))
    basis = np.stack([a, np.cross(n, a), n])
    local = (p - c) @ basis.T
    w = amount * np.maximum(0, 1 - ((local / r) ** 2).sum(1)) ** 2
    bulge = 1 / np.sqrt(1 - w) - 1
    return (local * np.stack([-w, bulge, bulge], 1)) @ basis, w


def compact_handles(points, centers, radii, offsets):
    """Blend overlapping ellipsoidal controls with exact zero outside support."""
    p, c, r, d = [np.asarray(x, float) for x in (points, centers, radii, offsets)]
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or c.ndim != 2
        or c.shape[1] != 3
        or c.shape != r.shape
        or c.shape != d.shape
        or np.any(r <= 0)
        or not all(np.isfinite(x).all() for x in (p, c, r, d))
    ):
        raise ValueError("expected finite Nx3 arrays and positive radii")
    out = np.zeros_like(p)
    weight = np.zeros(len(p))
    for origin, scale, delta in zip(c, r, d):
        u = (p - origin) / scale
        w = np.maximum(0, 1 - np.einsum("ij,ij->i", u, u)) ** 2
        weight += w
        out += w[:, None] * delta
    return out / np.maximum(1, weight[:, None])


def _section_parameter(offset, widths):
    """Map the two margins and seam to -1, 0, 1 with a shared seam slope."""
    width = np.where(offset < 0, widths[:, 0], widths[:, 1])
    # Two monotone quadratics. Their shared derivative is the harmonic
    # mean of the two secants. Continue linearly outside either margin.
    t = np.abs(offset) / width
    s = width / widths.mean(axis=1)
    inside = np.minimum(t, 1.)
    return np.sign(offset) * (
        inside * (s + (1. - s) * inside) + (t - inside) * (2. - s)
    )


def sculpt_ribbon(points, path, profile, *, taper=.25, widths=None):
    """Signed vector displacement across a curved stroke in a local XYZ frame.

    path rows: increasing X, center Y, surface Z, depth radius.
    profile rows: increasing Y offset, dX, dY, dZ. End displacements must vanish.
    Optional widths per path row: positive distances to the negative and
    positive Y margins. Profile coordinates then use -1 and +1 at the
    margins, with a continuous slope at the seam. Offsets remain in
    physical units. Use a finite minimum width and taper at pinched ends.
    """
    from scipy.interpolate import PchipInterpolator
    p, a, b = (np.asarray(v, float) for v in (points, path, profile))
    if (p.ndim != 2 or p.shape[1] != 3 or not 0 < taper <= .5
            or any(v.ndim != 2 or v.shape[1] != 4 or len(v) < 2
                   or np.any(np.diff(v[:,0]) <= 0) for v in (a,b))
            or not all(np.isfinite(v).all() for v in (p,a,b))
            or np.any(a[:,3] <= 0) or b[[0,-1],1:].any()):
        raise ValueError("invalid stroke path, depth or cross section")
    out = np.zeros_like(p)
    ids = np.flatnonzero((p[:,0] > a[0,0]) & (p[:,0] < a[-1,0]))
    x,y,z = p[ids].T
    cy,cz,r = PchipInterpolator(a[:,0],a[:,1:])(x).T
    offset = y - cy
    if widths is not None:
        widths = np.asarray(widths, float)
        if (widths.shape != (len(a), 2) or not np.isfinite(widths).all()
                or np.any(widths <= 0)):
            raise ValueError("expected two positive half widths per path sample")
        offset = _section_parameter(offset, PchipInterpolator(a[:,0], widths)(x))
    t = (x-a[0,0])/(a[-1,0]-a[0,0])
    u = np.minimum(1.,np.minimum(t,1-t)/taper)
    weight = u*u*(3-2*u)*np.maximum(0.,1-((z-cz)/r)**2)**2
    curve = PchipInterpolator(b[:,0],b[:,1:])
    slopes = curve.derivative()(b[:,0])
    slopes[[0,-1]] = 0.
    from scipy.interpolate import CubicHermiteSpline
    stroke = CubicHermiteSpline(b[:,0],b[:,1:],slopes)
    out[ids] = weight[:,None]*stroke(np.clip(offset,b[0,0],b[-1,0]))
    return out


def compression_fold(points, path, widths, *, depth, compression, shoulders=(.5, .5),
                     taper=.25):
    """A local fold in a surface chart (along, across, outward), in mesh units.

    Each path row is (along, crease center, surface depth, depth falloff radius).
    Widths give the two distances to the lifted shoulders. Compression is a
    fraction of the narrower width. End caps fade to zero. Combine strokes in
    rest space, then guard the assembled mesh before use.
    """
    a = np.asarray(path, float)
    heights = np.asarray(shoulders, float)
    if (a.ndim != 2 or a.shape[1] != 4 or heights.shape != (2,)
            or not np.isfinite(heights).all() or np.any(heights < 0)
            or not np.isfinite(depth) or depth < 0 or not 0 <= compression < 1):
        raise ValueError("invalid fold controls")
    w = np.broadcast_to(np.asarray(widths, float), (len(a), 2))
    # Dimensionless lateral stroke, scaled below at each sample. Both flanks
    # move inwards without introducing a jump at the trough.
    profile = [
        (-2.75, 0, 0, 0), (-1., 0, compression, heights[0]),
        (0., 0, 0, -depth), (1., 0, -compression, heights[1]), (2.75, 0, 0, 0)
    ]
    out = sculpt_ribbon(points, a, profile, widths=w, taper=taper)
    from scipy.interpolate import PchipInterpolator
    x = np.clip(np.asarray(points, float)[:, 0], a[0, 0], a[-1, 0])
    out[:, 1] *= PchipInterpolator(a[:, 0], w)(x).min(axis=1)
    return out


def ribbon_modes(points, path, profile, *, shift=1., width=.15, tilt=1., taper=.25,
                 widths=None):
    """Nx3x4 bundle modes: gain, center shift, fractional width and end tilt.

    Symmetric secants approximate small profile edits in rest coordinates.
    Shift and tilt are in path units. The tilt pivots at the path midpoint.
    """
    a,b = np.asarray(path,float),np.asarray(profile,float)
    def sample(curve, section):
        return sculpt_ribbon(points,curve,section,taper=taper,widths=widths)
    base = sample(a,b)
    if not np.isfinite([shift,width,tilt]).all() or not 0 <= width < 1:
        raise ValueError("invalid ribbon increments")
    u = 2*(a[:,0]-a[0,0])/np.ptp(a[:,0])-1
    def move(dy):
        delta = np.zeros_like(a)
        delta[:,1] = dy
        return .5*(sample(a+delta,b)-sample(a-delta,b))
    delta = np.zeros_like(b)
    delta[:,0] = b[:,0]*width
    spread = .5*(sample(a,b+delta)-sample(a,b-delta))
    return np.stack([base,move(shift),spread,move(u*tilt)],axis=-1)
