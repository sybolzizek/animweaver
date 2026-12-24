"""Reconstruct editable metric surfaces from calibrated orthographic image masks."""

from dataclasses import dataclass

import numpy as np
from .worn_surface import normals
from scipy.ndimage import distance_transform_edt, map_coordinates

from .space import surface


def smooth_max(a, b, radius):
    if radius < 0:
        raise ValueError("negative rounding radius")
    if not radius:
        return np.maximum(a, b)
    return np.maximum(a, b) + np.maximum(0, radius - abs(a - b)) ** 2 / (4 * radius)


@dataclass
class View:
    """2x4 pixel camera with orthogonal rows; world lengths share one unit."""

    mask: np.ndarray
    camera: np.ndarray

    def __post_init__(self):
        self.mask = np.asarray(self.mask, bool)
        self.camera = np.asarray(self.camera, float)
        if (
            self.mask.ndim != 2
            or not self.mask.any()
            or self.mask.all()
            or self.camera.shape != (2, 4)
            or not np.isfinite(self.camera).all()
        ):
            raise ValueError("expected a finite affine camera and nonempty mask")
        scales = np.linalg.norm(self.camera[:, :3], axis=1)
        if (
            np.any(scales <= 0)
            or abs(np.dot(*self.camera[:, :3]) / np.prod(scales)) > 1e-5
        ):
            raise ValueError("orthogonal nondegenerate image axes required")
        sampling = 1 / scales[::-1]
        padded = np.pad(self.mask, 1)
        self.distance = (
            distance_transform_edt(~padded, sampling=sampling)
            - distance_transform_edt(padded, sampling=sampling)
        )[1:-1, 1:-1]
        a = np.cross(self.camera[1, :3], self.camera[0, :3])
        self.axis = a / np.linalg.norm(a)
        self.scale = scales

    def pixels(self, points):
        return np.asarray(points) @ self.camera[:, :3].T + self.camera[:, 3]

    def sample(self, image, points, *, fill=0.0):
        xy = self.pixels(points)
        idx = xy[..., ::-1].reshape(-1, 2).T
        image = np.asarray(image)
        if image.shape[:2] != self.mask.shape:
            raise ValueError("image and mask dimensions differ")
        if image.ndim == 2:
            return map_coordinates(
                image, idx, order=1, mode="constant", cval=fill
            ).reshape(xy.shape[:-1])
        if image.ndim == 3:
            return np.stack(
                [
                    self.sample(channel, points, fill=fill)
                    for channel in image.transpose(2, 0, 1)
                ],
                axis=-1,
            )
        raise ValueError("expected image channels")

    def field(self, points):
        return self.sample(self.distance, points, fill=float(self.distance.max()))


def hull(views, lower, upper, *, resolution=144, rounding=0.006, modifier=None):
    """Smooth signed-distance intersection sampled by the existing space operator."""
    if len(views) < 2 or not 24 <= resolution <= 320:
        raise ValueError("expected two or more views and bounded grid resolution")

    def field(points):
        distance = views[0].field(points)
        for view in views[1:]:
            distance = smooth_max(distance, view.field(points), rounding)
        return modifier(points, distance) if modifier is not None else distance

    return surface(field, np.asarray(lower), np.asarray(upper), resolution)





def fuse_fields(points, normal, views, fields, *, priorities=None, exponent=3):
    """Fuse registered per-pixel channels using facing and support. Last channel is trust."""
    p, n = np.asarray(points), np.asarray(normal)
    if p.shape != n.shape or len(views) != len(fields) or not views:
        raise ValueError("incompatible fields and surface")
    priorities = np.ones(len(views)) if priorities is None else priorities
    if len(priorities) != len(views):
        raise ValueError("one priority per view")
    count = fields[0].shape[-1] - 1
    total = np.zeros((*p.shape[:-1], count))
    support = np.zeros(p.shape[:-1])
    for view, image, priority in zip(views, fields, priorities):
        if image.shape[-1] != count + 1:
            raise ValueError("incompatible channels")
        sample = view.sample(image, p)
        w = np.maximum(n @ view.axis, 0) ** exponent
        w *= np.clip(sample[..., -1], 0, 1) * priority
        total += sample[..., :-1] * w[..., None]
        support += w
    return total / np.maximum(support[..., None], 1e-8), support


def relative_detail(depth, confidence, *, radius, displacement):
    """Local relative-depth residual in world units with bounded amplitude.

    Preserve calibrated silhouettes and leave the metric low frequencies to the hull.
    """
    from scipy.ndimage import gaussian_filter

    depth = np.asarray(depth, float)
    weight = np.asarray(confidence, float)
    if depth.shape != weight.shape or radius <= 0 or displacement < 0:
        raise ValueError("invalid relative-depth observation")
    valid = np.isfinite(depth) & np.isfinite(weight) & (weight > 0.25)
    w = np.where(valid, np.clip(weight, 0, 1), 0)
    d = np.where(valid, depth, 0)
    blur = gaussian_filter(w, radius)
    mean = gaussian_filter(d * w, radius) / np.maximum(blur, 1e-8)
    residual = d - mean
    scale = np.percentile(np.abs(residual[valid]), 90) if valid.any() else 0
    offset = -np.tanh(residual / max(scale, 1e-8)) * displacement
    return offset, w * np.clip(blur * 1.25, 0, 1)


def guarded_detail(vertices, faces, displacement, support, *, smoothing=5, limit=0.002):
    """Smooth bounded relative depth on mesh adjacency, then guard triangle quality."""
    from scipy.sparse import coo_matrix, diags
    from .surface_edit.graph_fit import local_guard

    p, f = np.asarray(vertices, float), np.asarray(faces, int)
    d, w = np.asarray(displacement, float).reshape(-1), np.asarray(support, float)
    if (
        len(d) != len(p)
        or w.shape != (len(p),)
        or not np.isfinite(d).all()
        or not np.isfinite(w).all()
        or limit <= 0
        or smoothing < 0
    ):
        raise ValueError("invalid detail displacement")
    edges = np.unique(
        np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0
    )
    i, j = edges.T
    graph = coo_matrix(
        (np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(len(p), len(p))
    ).tocsr()
    graph = diags(1 / np.maximum(1, np.asarray(graph.sum(1)).ravel())) @ graph
    shift = np.clip(d, -limit, limit) * np.clip(w, 0, 1)
    for _ in range(smoothing):
        shift = 0.5 * (shift + graph @ shift)
    # Smooth the displacement vector as well to prevent straddling a sliver edge.
    proposal = normals(p, f) * shift[:, None]
    proposal = 0.5 * (proposal + graph @ proposal)
    result, retained = local_guard(
        p,
        f,
        p,
        p + proposal,
        area=0.45,
        stretch=(0.6, 1.65),
        min_normal_dot=0.45,
        projected_area=False,
        repair_steps=3,
    )
    return result, dict(
        retained=float(retained.mean()),
        max_offset=float(np.linalg.norm(result - p, axis=1).max()),
    )


def transverse_spans(view, stations, *, axis, transverse, blur=0):
    """Sample a single-interval orthographic silhouette on parallel metric planes."""
    from scipy.ndimage import gaussian_filter1d

    cam = view.camera
    row = np.argmax(abs(cam[:, axis]))
    if (
        axis == transverse
        or not np.isclose(abs(cam[row, axis]), view.scale[row])
        or not np.isclose(abs(cam[1 - row, transverse]), view.scale[1 - row])
    ):
        raise ValueError("axis aligned view required")
    m = view.mask if row else view.mask.T
    valid = m.any(axis=1)
    if valid.sum() < 2:
        raise ValueError("insufficient scanlines")
    idx = np.flatnonzero(valid)
    bounds = np.stack([m.argmax(1) - 0.5, m.shape[1] - 0.5 - m[:, ::-1].argmax(1)], 1)[
        idx
    ]
    x = (idx - cam[row, 3]) / cam[row, axis]
    b = np.sort((bounds - cam[1 - row, 3]) / cam[1 - row, transverse], axis=1)
    order = np.argsort(x)
    y = np.stack([np.interp(stations, x[order], v[order]) for v in b.T], -1)
    if blur:
        y = gaussian_filter1d(y, blur / np.mean(np.diff(stations)), axis=0)
    return y, (x.min(), x.max())


def rounded_field(
    stations, width, height, *, power=2, lower_power=2, skew=0, waist=0.5
):
    """Cross-section prior for single-lobed envelopes along X. Width and height are Y/Z bounds."""
    x = np.asarray(stations, float)
    w, h = np.asarray(width, float), np.asarray(height, float)
    if (
        x.ndim != 1
        or len(x) < 3
        or np.any(np.diff(x) <= 0)
        or w.shape != h.shape
        or w.shape != (len(x), 2)
        or np.any(np.diff(w) <= 0)
        or np.any(np.diff(h) <= 0)
        or not 0 < waist < 1
        or min(power, lower_power) <= 1
    ):
        raise ValueError("invalid envelope")
    params = np.column_stack([w, h, np.broadcast_to(skew, x.shape)])
    if not np.isfinite(params).all() or not np.isfinite(x).all():
        raise ValueError("invalid samples")

    def field(points):
        u, y, z = np.moveaxis(np.asarray(points), -1, 0)
        l, r, b, t, k = [np.interp(u, x, v) for v in params.T]
        a = (r - l) * 0.5
        center = b + (t - b) * waist
        c = np.where(z > center, t - center, center - b)
        dz = (z - center) / c
        dy = (y - (l + r) * 0.5) / a - k * np.maximum(dz, 0) ** 2
        n = np.where(z > center, power, lower_power)
        d = ((abs(dy) ** n + abs(dz) ** n) ** (1 / n) - 1) * np.minimum(a, c)
        return np.maximum(d, np.maximum(x[0] - u, u - x[-1]))

    return field


def support_envelope(
    carrier, samples, *, spacing=0.002, clearance=0.003, smooth=0.012, directions=64
):
    """Fit a support inside a longitudinal carrier. Requires single convex YZ slices."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from .space import surface

    p, a = (np.asarray(v, float) for v in (carrier, samples))
    if (
        min(spacing, smooth) <= 0
        or clearance < 0
        or directions < 8
        or any(
            v.ndim != 2 or v.shape[1] != 3 or len(v) < 4 or not np.isfinite(v).all()
            for v in (p, a)
        )
    ):
        raise ValueError("invalid envelope")
    theta = np.arange(directions) * 2 * np.pi / directions
    axes = np.stack([np.cos(theta), np.sin(theta)], 1)
    lo, hi = p[:, 0].min(), p[:, 0].max()
    x = np.linspace(lo, hi, int((hi - lo) / spacing) + 1)

    def profiles(q):
        k = (
            np.rint((q[:, 0] - lo) / np.ptp(x) * (len(x) - 1))
            .astype(int)
            .clip(0, len(x) - 1)
        )
        y = np.full((len(x), directions), -np.inf)
        np.maximum.at(y, k, q[:, 1:] @ axes.T)
        valid = np.isfinite(y[:, 0])
        return np.array([np.interp(x, x[valid], v[valid]) for v in y.T]).T

    b = gaussian_filter1d(profiles(p), 0.004 / spacing, axis=0)
    center = a.mean(0)

    def transform(t):
        return Rotation.from_rotvec(t[3:]).apply(a - center) + center + t[:3]

    def residual(t):
        q = transform(t)
        r = (q[:, 0] - lo) / np.ptp(x) * (len(x) - 1)
        k = np.floor(r).astype(int).clip(0, len(x) - 2)
        d = b[k] + (b[k + 1] - b[k]) * np.clip(r - k, 0, 1)[:, None]
        excess = (q[:, 1:] @ axes.T - d).max(1) + clearance
        return np.r_[
            np.maximum(excess, 0),
            np.minimum(q[:, 0] - lo, 0),
            np.maximum(q[:, 0] - hi, 0),
            t[:3] * 2,
            t[3:] * 0.09,
        ]

    bounds = np.array([0.025] * 3 + [0.2] * 3)
    t = least_squares(residual, np.zeros(6), bounds=(-bounds, bounds), max_nfev=36).x
    q = transform(t)
    req = profiles(q) + clearance
    req[(x < q[:, 0].min()) | (x > q[:, 0].max())] = -np.inf
    # Diffuse positive support deficits longitudinally and around the section.
    pad = np.maximum(req - b, 0)
    blur = lambda u: gaussian_filter1d(
        gaussian_filter1d(u, smooth / spacing, axis=0),
        directions / 32,
        axis=1,
        mode="wrap",
    )
    gain = blur(pad)
    for _ in range(5):
        gain += blur(np.maximum(pad - gain, 0))
    d = b + gain

    def field(points):
        i = np.argmin(abs(x - points[0, 0, 0]))
        f = (points[..., 1:] @ axes.T - d[i]).max(-1)
        return smooth_max(f, max(lo - points[0, 0, 0], points[0, 0, 0] - hi), smooth)

    margin = spacing * 4
    v, f = surface(
        field,
        [
            lo - margin,
            *np.minimum(p.min(0)[1:], q.min(0)[1:]) - (clearance + margin + gain.max()),
        ],
        [
            hi + margin,
            *np.maximum(p.max(0)[1:], q.max(0)[1:]) + (clearance + margin + gain.max()),
        ],
        resolution=len(x) + 8,
    )
    return v, f, q, t
