"""Body-referenced fitted courses. Inputs and pattern lengths are in metres."""

from dataclasses import dataclass
import numpy as np
from .pattern_cut import section, layout_svg
from .tailoring import Pattern
from .inverse_cut import develop, inspect_seams
from .wardrobe import save_cut


@dataclass
class Form:
    levels: dict
    stations: np.ndarray
    measures: dict


def measure(points, levels, band=0.004):
    """Use isolated upright torso samples, without arms or clothing."""
    from scipy.spatial import ConvexHull

    p = np.asarray(points, float)
    if len(levels) < 2 or not np.isfinite(p).all() or band <= 0:
        raise ValueError("invalid measurement input")
    rows = []
    data = {}
    for key, z in sorted(levels.items(), key=lambda it: it[1]):
        lo, hi = section(p, z, band)
        sample = p[np.abs(p[:, 2] - z) <= band, :2]
        if np.linalg.matrix_rank(sample - sample.mean(0)) < 2:
            raise ValueError("collapsed station")
        rows.append([z, *((hi + lo) / 2), *((hi - lo) / 2)])
        data[key] = dict(
            height=z,
            width=hi[0] - lo[0],
            depth=hi[1] - lo[1],
            girth=ConvexHull(sample).area,
        )
    if np.any(np.diff(np.array(rows)[:, 0]) <= 0):
        raise ValueError("repeated height")
    return Form(dict(levels), np.asarray(rows), data)


@dataclass(frozen=True)
class Course:
    name: str
    start: str
    stop: object
    rows: int
    ease: float = 0.01
    flare: object = None
    edge: object = None
    sweep: float = 0.0
    join: bool = False


def draft(form, courses, *, panels=12, columns=6):
    """Build ring panels. Flare returns radial offsets from measured semi-axes.
    Edge returns a height offset from the terminal level. Join only matching rings."""
    from scipy.interpolate import PchipInterpolator

    if panels < 3 or columns < 1 or not courses:
        raise ValueError("invalid subdivisions")
    fit = PchipInterpolator(form.stations[:, 0], form.stations[:, 1:], axis=0)
    p = Pattern()
    prev = last = None
    for item in courses:
        z0 = form.levels[item.start]
        z1 = form.levels[item.stop] if isinstance(item.stop, str) else item.stop
        if item.rows < 2 or z0 == z1:
            raise ValueError("invalid course")
        u = np.linspace(0, 1, item.rows + 1)[:, None]
        a = np.linspace(0, 2 * np.pi, panels * columns + 1)[None, :]
        theta = a + item.sweep * u
        z = z0 + (z1 - z0) * u + np.zeros_like(a)
        if item.edge:
            z += item.edge(a) * u**2
        if np.any(np.diff(z, axis=0) * (z1 - z0) <= 0):
            raise ValueError("edge reverses course")
        x, y, w, h = fit(np.clip(z, *form.stations[[0, -1], 0])).transpose(2, 0, 1)
        delta = item.ease + (item.flare(u, a) if item.flare else 0)
        if np.any(np.minimum(w, h) + delta <= 0):
            raise ValueError("collapsed ring")
        grid = np.stack(
            [x + (w + delta) * np.sin(theta), y - (h + delta) * np.cos(theta), z],
            axis=-1,
        )
        if item.join and (prev is None or not np.allclose(grid[0], last, atol=1e-6)):
            raise ValueError("incompatible join")
        last = grid[-1]
        group = []
        for i in range(panels):
            g = grid[:, i * columns : (i + 1) * columns + 1]
            flat = develop(g)
            ids = p.panel(f"{item.name}-{i:02}", flat, g, flip=z1 > z0)
            if item.join:
                p.sew(prev[i][-1], ids[0])
            group.append(ids)
        for i, ids in enumerate(group):
            p.sew(group[i - 1][:, -1], ids[:, 0])
        prev = group
    inspect_seams(p)
    return p


def export(path, p, anchors):
    free, seams = inspect_seams(p)
    save_cut(path.with_suffix(".npz"), p, anchors)
    path.with_suffix(".svg").write_text(layout_svg(p), encoding="utf8")
    return dict(
        panels=len(p.parts),
        sewn_edges=len(seams),
        boundary_edges=len(free),
        max_edge_difference_mm=float(
            np.max(abs(seams[:, 2] - seams[:, 3]), initial=0) * 1000
        ),
    )


def wear(
    path,
    transforms,
    *,
    support=0.0,
    falloff=0.15,
    colliders=None,
    anchor="waist",
    **settings,
):
    """Drive the waist socket, retaining graded foundation support along panel rows.
    Input is a rigid world track starting at the rest frame. Output is local cache."""
    from .wardrobe import load_cut, relative_tracks
    from .native_drape import simulate
    from .pattern_cut import transfer_uv

    if not 0 <= support <= 1 or falloff <= 0:
        raise ValueError("bad support range")
    p, sockets = load_cut(path)
    t = relative_tracks({"waist": transforms})["waist"]
    xyz, f, idx = p.join(p.arrays()[1])
    w = np.zeros(len(xyz))
    for ids, *_ in p.parts.values():
        u = np.linspace(0, 1, len(ids))
        pin = np.clip((support - u) / falloff + 1, 0, 1)
        np.maximum.at(w, idx[ids], np.broadcast_to(pin[:, None], ids.shape))
    if anchor not in sockets:
        raise ValueError("unknown anchor")
    if not np.allclose(
        t[:, :3, :3] @ t[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-5
    ) or np.any(np.linalg.det(t[:, :3, :3]) < 0):
        raise ValueError("expected proper rigid track")
    w[idx[sockets[anchor]]] = 1
    g = xyz @ t[:, :3, :3].transpose(0, 2, 1) + t[:, None, :3, 3]
    if support < 1:
        import bpy

        group = (
            colliders
            if colliders is not None
            else bpy.data.collections.new("Free border")
        )
        try:
            y = simulate(g, f, w, group, **settings)
        finally:
            if colliders is None:
                bpy.data.collections.remove(group)
        local = (y - t[:, None, :3, 3]) @ t[:, :3, :3]
        local[:, w == 1] = xyz[w == 1]
    else:
        local = xyz[None]
    return local, f, transfer_uv(p), {k: idx[v[0]] for k, v in p.parts.items()}
