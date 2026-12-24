"""Metric layout and sections for one open run meeting a perpendicular wall.

A station is a centre of support, never an endpoint for the infill pattern.
Distances are world units. This is a geometric fit, not a structural load calculation.
"""

from dataclasses import dataclass
import numpy as np
from .freeform import loft


@dataclass(frozen=True)
class Span:
    start: float
    end: float
    radius: float
    ring: float
    clear: tuple
    panels: int

    @property
    def axis(self):
        return (self.start + self.end) * 0.5

    @property
    def grid(self):
        return np.linspace(*self.clear, self.panels + 1)

    @property
    def seat_edges(self):
        """Plan intervals supporting the two springing stones."""
        r, t = self.radius, self.ring
        return ((self.axis - r - t, self.axis - r), (self.axis + r, self.axis + r + t))


def spans(runs, end_wall, *, seat, ring, plinth, repeat, edge, tol=1e-4):
    """Recover contiguous complete openings up to a wall, inclusive of its end post.

    runs are layout lines between supports. The terminal post must be within
    half its bearing width of the wall. edge is the inset of the arch from the
    edge of the bearing. Adjacent archivolts must leave space between them.
    """
    a = np.asarray(runs, float)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or not len(a)
        or not np.isfinite(a).all()
        or not np.isfinite([end_wall, seat, ring, plinth, repeat, edge, tol]).all()
        or min(seat, ring, plinth, repeat, tol) <= 0
        or edge < 0
        or ring + edge >= seat * 0.5
    ):
        raise ValueError("invalid support or ring")
    a = np.sort(a, axis=1)
    a = a[np.argsort(a[:, 0])]
    starts = a[:, 0]
    if np.any(a[:, 1] - starts <= tol) or np.any(np.abs(a[1:, 0] - a[:-1, 1]) > tol):
        raise ValueError("disconnected or overlapping bays")
    stations = np.r_[a[0, 0], (a[1:, 0] + a[:-1, 1]) * 0.5, a[-1, 1]]
    i = int(np.argmin(abs(stations - end_wall)))
    if i == 0 or abs(stations[i] - end_wall) > seat * 0.5 + tol:
        raise ValueError("return wall needs a bearing station")
    result = []
    for left, r in zip(stations[:i], stations[1 : i + 1]):
        clear = (left + plinth * 0.5, r - plinth * 0.5)
        radius = (r - left - seat) * 0.5 + edge
        if radius <= tol or clear[1] - clear[0] <= tol:
            raise ValueError("no free opening")
        count = max(1, round((clear[1] - clear[0]) / repeat))
        result.append(
            Span(float(left), float(r), float(radius), float(ring), clear, count)
        )
    return result


def bearing_fraction(interval, support):
    """Fraction of a contact line actually on the given seat."""
    a, b = interval
    c, d = support
    if b <= a or d <= c:
        raise ValueError("invalid bearing")
    return max(0.0, min(b, d) - max(a, c)) / (b - a)


def relief_post(uv, depth, width, height, *, samples=80, levels=320):
    """Intersect four identical measured elevations on the 45 degree bisectors.

    Each section trims its own return at the first intersection. The four
    sides share corner vertices, but have independent loop UVs. The observed
    side can include overscan/background. The post is closed at both ends.
    """
    from scipy.interpolate import LinearNDInterpolator

    uv, d = np.asarray(uv, float), np.asarray(depth, float)
    if (
        uv.shape != (d.size, 2)
        or d.ndim != 1
        or len(d) < 4
        or min(width, height) <= 0
        or not np.isfinite([width, height]).all()
        or not np.isfinite(uv).all()
        or not np.isfinite(d).all()
        or min(samples, levels) < 8
        or not (0 <= d.min() <= d.max() < width / 2)
    ):
        raise ValueError("invalid relief support or resolution")
    front = LinearNDInterpolator(uv, d)
    core = width * 0.5 - d.max()
    v = np.linspace(0, 1, levels)[:, None]

    def radius(x):
        # Reflect the sampled half-section to close both sides of each return.
        a = front(0.5 + x / width, v)
        b = front(0.5 - x / width, v)
        return core + (a + b) * 0.5

    grid = np.linspace(0, width * 0.5, 4 * samples + 1)
    diff = radius(grid) - grid
    if not np.isfinite(diff).all():
        raise ValueError("need full rectangular observation coverage")
    diff[:, -1] = np.minimum(diff[:, -1], 0.0)
    k = np.argmax(diff <= 0, axis=1)
    i = np.arange(levels)
    a = diff[i, k - 1]
    b = diff[i, k]
    w = (grid[k - 1] + (grid[k] - grid[k - 1]) * a / (a - b))[:, None]
    x = w * np.linspace(-1, 1, samples + 1)
    r = np.maximum(abs(x), radius(x))
    r[:, [0, -1]] = w
    # Primary elevation looks towards +Y, horizontal texture coordinate runs along +X.
    rings = []
    for xx, yy in ((x, -r), (r, x), (-x, r), (-r, -x)):
        rings.append(
            np.stack(np.broadcast_arrays(xx[:, :-1], yy[:, :-1], v * height), axis=2)
        )
    rings = np.concatenate(rings, axis=1)
    p, quads = loft(rings, cap=False)
    q = np.asarray(quads, dtype="i")
    corner = np.stack(np.broadcast_arrays(x / width + 0.5, v), axis=2)
    uvs = np.stack(
        (corner[:-1, :-1], corner[:-1, 1:], corner[1:, 1:], corner[1:, :-1]), axis=2
    )
    uvs = np.tile(uvs, (1, 4, 1, 1)).reshape(-1, 4, 2)
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    f = q[:, tri].reshape(-1, 3)
    tex = uvs[:, tri].reshape(-1, 3, 2)
    side_faces = len(f)
    for end in (0, 1):
        order = np.arange(samples * 4)
        if not end:
            order = order[::-1]
        ids = order + end * (levels - 1) * samples * 4
        caps = np.c_[ids, np.roll(ids, -1), np.full(len(ids), len(p))]
        p = np.vstack((p, [0, 0, height * end]))
        f = np.vstack((f, caps))
        tex = np.vstack((tex, 0.5 + p[caps, :2] / width))
    return dict(
        p=p.astype("f"),
        f=f.astype("i"),
        uv=tex.astype("f"),
        side_faces=side_faces,
        envelope=np.c_[v[:, 0] * height, r[:, samples // 2], w[:, 0]].astype("f"),
    )


def courses(start, end, low, high, *, pitch, rise, offset=0.5):
    """Running bond between two bounds. Use half-bats rather than end slivers."""
    if (
        not np.isfinite([start, end, low, high, pitch, rise, offset]).all()
        or min(end - start, high - low, pitch, rise) <= 0
        or not 0 <= offset <= 1
    ):
        raise ValueError("invalid ashlar bounds")
    rows = max(1, round((high - low) / rise))
    n = max(1, round((end - start) / pitch))
    z = np.linspace(low, high, rows + 1)
    for i, (bottom, top) in enumerate(zip(z, z[1:])):
        shift = offset if i % 2 and n > 1 else 0.0
        edges = np.arange(n + 1) + shift
        edges = np.r_[0.0, edges[(edges >= 0.4) & (edges <= n - 0.4)], n]
        x = start + (end - start) * edges / n
        for left, r in zip(x, x[1:]):
            yield float(left), float(r), float(bottom), float(top)


def spandrel(span, top, *, subdivisions=90):
    """Elevation of the continuous masonry above an arch, coordinates relative to its axis."""
    r = span.radius + span.ring
    half = (span.end - span.start) * 0.5
    if not r < min(top, half) or subdivisions < 4:
        raise ValueError("arch does not fit below wall plate")
    angle = np.linspace(np.pi, 0.0, subdivisions + 1)
    return np.vstack(
        [
            [-half, 0.0],
            np.c_[np.cos(angle), np.sin(angle)] * r,
            [half, 0.0],
            [half, top],
            [-half, top],
        ]
    )


def reveal(span, *, depth, lip):
    """Closed radial section of a stepped stone arch, with recessed soffit and two arrises."""
    r, m = span.radius, span.ring
    if not 0 < lip < min(depth / 5, m / 4):
        raise ValueError("moulding outside arch section")
    a = depth / 2
    side = [
        (r, a),
        (r + lip * 0.48, a),
        (r + lip * 0.48, a + lip * 0.43),
        (r + lip * 1.25, a + lip * 0.43),
        (r + lip * 1.25, a + lip * 0.16),
        (r + lip * 1.55, a + lip * 0.16),
        (r + lip * 1.55, a),
        (r + m - lip, a),
        (r + m - lip, a + lip * 0.37),
        (r + m - lip * 0.5, a + lip * 0.37),
        (r + m - lip * 0.5, a + lip * 0.74),
        (r + m, a + lip * 0.74),
    ]
    return np.array(side + [(x, -y) for x, y in reversed(side)])
