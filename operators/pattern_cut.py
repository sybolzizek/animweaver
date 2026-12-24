"""Measure sections and prepare matched flat boundaries before draping (metres)."""

import numpy as np
from .freeform import coons


def section(points, height, band, *, xlim=None):
    """Bounds of an isolated horizontal slice. Crop away neighboring limbs upstream."""
    p = np.asarray(points, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or not np.isfinite([height, band]).all()
        or band <= 0
    ):
        raise ValueError("Invalid section")
    mask = np.abs(p[:, 2] - height) <= band
    if xlim is not None:
        mask &= (p[:, 0] >= xlim[0]) & (p[:, 0] <= xlim[1])
    if mask.sum() < 3:
        raise ValueError("Not enough samples")
    return np.stack([p[mask, :2].min(0), p[mask, :2].max(0)])


def matched_edges(a, b, count, *, notches=()):
    """Pair different sample counts by arc length, preserving both rest lengths.
    Interior notches are matching normalized arc fractions. Local differences
    allocate ease between registration marks. Use before constructing the panels.
    """
    marks = np.asarray([(0, 0), *notches, (1, 1)], float)
    if (
        not isinstance(count, int)
        or count < len(marks)
        or marks.shape != (len(marks), 2)
        or not np.isfinite(marks).all()
        or np.any(np.diff(marks, axis=0) <= 0)
    ):
        raise ValueError("Invalid edge correspondence")
    intervals = np.diff(marks, axis=0)
    ideal = intervals.mean(1) * (count - len(marks))
    cells = np.floor(ideal).astype(int) + 1
    cells[np.argsort(-(ideal - np.floor(ideal)))[: count - 1 - cells.sum()]] += 1
    samples = np.vstack(
        [
            *(
                np.linspace(p, q, n, endpoint=False)
                for p, q, n in zip(marks, marks[1:], cells)
            ),
            marks[-1],
        ]
    )

    def sample(edge, t):
        x = np.asarray(edge, float)
        if (
            x.ndim != 2
            or x.shape[1] not in (2, 3)
            or len(x) < 2
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid boundary")
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        if np.any(np.diff(s) <= 0):
            raise ValueError("Repeated point")
        return np.column_stack([np.interp(t * s[-1], s, y) for y in x.T]), s[-1]

    x, u = sample(a, samples[:, 0])
    y, v = sample(b, samples[:, 1])
    return x, y, intervals[:, 1] * v - intervals[:, 0] * u


def panel_grid(start, end, left, right):
    """Transfinite 2D panel from four shaped edges. Returns rows x columns x XY."""
    curves = []
    for x in (start, end, left, right):
        a = np.asarray(x, float)
        if a.ndim != 2 or a.shape[1] != 2:
            raise ValueError("Expected XY edges")
        curves.append(np.column_stack([a, np.zeros(len(a))]))
    p, faces = coons(*curves)
    q = p[np.asarray(faces)]
    area = np.cross(np.roll(q, -1, axis=1) - q, np.roll(q, 1, axis=1) - q)[..., 2]
    if not ((area > 1e-12).all() or (area < -1e-12).all()):
        raise ValueError("Folded flat panel")
    return p.reshape(len(left), len(start), 3)[:, :, :2]


def transfer_uv(pattern):
    """Physical XY for each loop, in face order. Keep seam sides distinct after weld."""
    rest, _, faces, _, _ = pattern.arrays()
    return rest[faces, :2]


def relax_sewn(raw, guide, faces, *, limit, passes=2):
    """Bound simulated offsets on the welded topology. Preserve local wrinkles."""
    r, g = np.asarray(raw, float), np.asarray(guide, float)
    f = np.asarray(faces)
    if (
        r.shape != g.shape
        or r.ndim != 3
        or r.shape[-1] != 3
        or not np.isfinite(r).all()
        or not np.isfinite(g).all()
        or f.ndim != 2
        or not f.size
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= r.shape[1]
    ):
        raise ValueError("Invalid cache")
    cap = np.broadcast_to(limit, (r.shape[1],))[None, :, None]
    if not np.isfinite(cap).all() or (cap < 0).any() or passes < 0:
        raise ValueError("Invalid limit")
    x = r - g
    x *= np.minimum(
        1, cap / np.maximum(1.0e-12, np.linalg.norm(x, axis=-1, keepdims=True))
    )
    a = f.ravel()
    b = np.roll(f, 1, 1).ravel()
    degree = np.bincount(np.r_[a, b], minlength=r.shape[1])[:, None]
    for _ in range(passes):
        for d in x:
            avg = np.stack(
                [
                    np.bincount(a, w[b], minlength=len(d))
                    + np.bincount(b, w[a], minlength=len(d))
                    for w in d.T
                ],
                1,
            )
            d += 0.32 * (avg - degree * d) / np.maximum(1, degree)
    x *= np.minimum(
        1, cap / np.maximum(1.0e-12, np.linalg.norm(x, axis=-1, keepdims=True))
    )
    return g + x


def fit_boundary(reference, cut, *, ease, anchor=0.5, allow_span_change=False):
    """Fit a planar cutting edge to an absolute ease in metres, before panel_grid.
    Keep end points by adjusting deviations from the chord. If changing the
    span is allowed, uniformly scale the curve about a point on the chord.
    Always use the returned corners when constructing adjacent edges.
    """
    a, b = np.asarray(reference, float), np.asarray(cut, float)
    if (
        any(
            x.ndim != 2 or len(x) < 2 or x.shape[1] != 2 or not np.isfinite(x).all()
            for x in (a, b)
        )
        or not np.isfinite(ease)
        or not 0 <= anchor <= 1
    ):
        raise ValueError("Invalid edge")

    def length(x):
        return np.linalg.norm(np.diff(x, axis=0), axis=1).sum()

    old = length(b)
    base = length(a)
    target = base + ease
    if min(target, base, old) < 1.0e-10:
        raise ValueError("Degenerate edge")
    if allow_span_change:
        pivot = (1 - anchor) * b[0] + anchor * b[-1]
        return pivot + (b - pivot) * (target / old)
    span = np.linalg.norm(b[-1] - b[0])
    if target < span - 1.0e-10:
        raise ValueError(
            "Requested length is shorter than corner span. Recut the panel."
        )
    if span < 1.0e-10:
        raise ValueError("Expected open curve")
    param = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b, axis=0), axis=1))] / old
    chord = b[0] + param[:, None] * (b[-1] - b[0])
    deviation = b - chord
    if abs(target - span) < 1.0e-10:
        return chord
    if np.max(np.abs(deviation)) < 1.0e-12:
        raise ValueError("A straight edge cannot gain ease with fixed corners")
    low, high = 0.0, 1.0
    for _ in range(40):
        if length(chord + high * deviation) >= target:
            break
        high *= 2
    else:
        raise ValueError("Cannot fit cutting edge")
    for _ in range(48):
        m = 0.5 * (low + high)
        if length(chord + m * deviation) < target:
            low = m
        else:
            high = m
    return chord + deviation * high


def bridge_rows(guide, previous, rows):
    """Blend away from a stitched edge with a nonzero incoming tangent.

    guide is frames x longitudinal x seam x 3 starting at the shared row.
    previous is the neighboring row on the other panel in matching order.
    Return a copy with the shared row and all rows at and beyond rows unchanged.
    """
    g = np.asarray(guide, float)
    x = np.asarray(previous, float)
    if (
        g.ndim != 4
        or not g.size
        or g.shape[-1] != 3
        or x.shape != g[:, 0].shape
        or not isinstance(rows, int)
        or not 2 <= rows < g.shape[1] - 1
        or not np.isfinite(g).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid transition rows")
    a, b = g[:, 0], g[:, rows]
    direction = b - a

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-10)

    def handle(v):
        # Limit backtracking and the length of the tangent at tight bends.
        n = unit(direction)
        u = unit(v)
        c = np.sum(u * n, axis=-1, keepdims=True)
        return unit(u + n * np.maximum(0, 0.24 - c)) * np.linalg.norm(
            direction, axis=-1, keepdims=True
        )

    first, last = handle(a - x), handle(g[:, rows + 1] - b)
    t = (np.arange(1, rows) / rows)[None, :, None, None]
    out = g.copy()
    out[:, 1:rows] = (
        a[:, None]
        + t * t * (3 - 2 * t) * direction[:, None]
        + t * (1 - t) ** 2 * first[:, None]
        - t * t * (1 - t) * last[:, None]
    )
    return out


def draft_block(stations, shape, *, crown=None, unit=0.001):
    """Draft from (row, grain height, left, right) stations and optional top-edge offsets."""
    from scipy.interpolate import PchipInterpolator

    a = np.asarray(stations, float)
    m, n = shape
    if (
        a.ndim != 2
        or a.shape[1] != 4
        or a[0, 0] != 0
        or a[-1, 0] != m - 1
        or min(m, n) < 2
        or unit <= 0
    ):
        raise ValueError("invalid drafting stations")
    h, l, r = PchipInterpolator(a[:, 0], a[:, 1:], axis=0)(np.arange(m)).T
    x = np.linspace(l, r, n).T
    y = np.broadcast_to(h[:, None], x.shape).copy()
    if crown is not None:
        i, offset = crown
        if not 0 <= i < m - 1 or np.shape(offset) != (n,):
            raise ValueError("invalid crown")
        y[i:] += np.linspace(0, 1, m - i)[:, None] * np.asarray(offset)
    q = np.stack([x, y], -1) * unit
    u = q[:-1, 1:] - q[:-1, :-1]
    v = q[1:, :-1] - q[:-1, :-1]
    if (
        not np.isfinite(q).all()
        or (r <= l).any()
        or (np.diff(y, axis=0) <= 0).any()
        or (u[..., 0] * v[..., 1] <= u[..., 1] * v[..., 0]).any()
    ):
        raise ValueError("folded block")
    return q


def layout_svg(pattern, columns=4):
    """Metric SVG of seam lines without allowance. One group per rectangular cut."""
    from html import escape

    grids = {
        name: rest[:, :2].reshape(*ids.shape, 2) * 1000
        for name, (ids, rest, *_) in pattern.parts.items()
    }
    if not grids or columns < 1:
        raise ValueError("empty layout")
    w, h = np.max([np.ptp(p, axis=(0, 1)) for p in grids.values()], axis=0) + 50
    width = columns * w
    height = ((len(grids) + columns - 1) // columns) * h
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" viewBox="0 0 {width} {height}">'
    ]
    for i, (key, p) in enumerate(grids.items()):
        x, y = i % columns * w, i // columns * h
        q = p * [1, -1]
        q = q - q.min((0, 1)) + [15, 35]
        lines.append(
            f'<g transform="translate({x} {y})"><text x="15" y="23" font-size="17">{escape(key)}</text>'
        )
        for edge in [q[0], q[-1], q[:, 0], q[:, -1]]:
            data = " ".join(f"{a:.3f},{b:.3f}" for a, b in edge)
            lines.append(
                f'<polyline fill="none" stroke="black" stroke-width="0.8" points="{data}"/>'
            )
        lines.append("</g>")
    return "\n".join(lines + ["</svg>"])


def split_courses(pattern, charts, cuts):
    """Split rectangular panels at interior rows, retaining existing stitches and loop order."""
    from .tailoring import Pattern

    out = Pattern()
    meta = {}
    remap = np.empty(pattern.count, int)
    for name, (ids, rest, p, faces, _) in pattern.parts.items():
        rows = [0, *cuts.get(name, ()), len(ids) - 1]
        if min(np.diff(rows)) <= 0:
            raise ValueError("cuts must be strictly ordered interior rows")
        prev = None
        for j, (a, b) in enumerate(zip(rows, rows[1:])):
            key = name if len(rows) == 2 else f"{name}.{j}"
            sl = slice(a, b + 1)
            part = out.panel(
                key,
                rest[:, :2].reshape(*ids.shape, 2)[sl],
                p.reshape(*ids.shape, 3)[sl],
                faces[0, 0] != ids.min(),
            )
            if prev is not None:
                out.sew(prev, part[0])
            prev = part[-1]
            remap[ids[sl]] = part
            meta[key] = {
                k: (v[sl] if k in ("w", "uv") else v) for k, v in charts[name].items()
            }
    if pattern.stitches:
        out.sew(*remap[np.array(sorted(pattern.stitches))].T)
    return out, meta, remap


def articulation(flat, start, end, extra, profile):
    """Distribute signed grain ease across a hinge while keeping transverse coordinates."""
    q = np.array(flat, float, copy=True)
    if not 0 <= start < end < len(q) or np.shape(profile) != (q.shape[1],):
        raise ValueError("invalid hinge")
    t = np.clip((np.arange(len(q)) - start) / (end - start), 0, 1)
    q[..., 1] += extra * t[:, None] * np.asarray(profile)
    if not np.isfinite(q).all() or (np.diff(q[..., 1], axis=0) <= 0).any():
        raise ValueError("inverted grain")
    return q
