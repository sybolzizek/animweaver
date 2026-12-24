"""Blender-facing tools for projecting construction details onto an observed mesh."""

import numpy as np

from .surface_patches import cut, shell_topology


def polygon_field(points, polygon):
    """Signed 2D distance, positive inside a closed polygon."""
    p, poly = np.asarray(points, float), np.asarray(polygon, float)
    if p.shape[-1] != 2 or poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise ValueError("expected 2D points and a polygon")
    inside = np.zeros(p.shape[:-1], bool)
    distance = np.full(p.shape[:-1], np.inf)
    x, y = p[..., 0], p[..., 1]
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        v = b - a
        if np.dot(v, v) <= 1e-12:
            continue
        t = np.clip(((p - a) @ v) / np.dot(v, v), 0, 1)
        distance = np.minimum(
            distance, np.linalg.norm(p - a - t[..., None] * v, axis=-1)
        )
        if v[1]:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < a[0] + v[0] * (y - a[1]) / v[1])
    return np.where(inside, distance, -distance)


def projected_panel_field(
    vertices, normals, camera, polygon, *, facing=0.16, visibility=None
):
    """Signed field for a construction panel in one observed image."""
    m = np.asarray(camera, float)
    axis = np.cross(m[1, :3], m[0, :3])
    axis /= np.linalg.norm(axis)
    pixel_scale = np.linalg.norm(m[:, :3], axis=1).mean()
    field = polygon_field(vertices @ m[:, :3].T + m[:, 3], polygon) / pixel_scale
    if visibility is None:
        field = np.minimum(field, (normals @ axis - facing) * 0.025)
    else:
        visibility = np.asarray(visibility, float)
        if visibility.shape != (len(vertices),) or not np.isfinite(visibility).all():
            raise ValueError("expected a signed visibility margin per carrier vertex")
        field = np.minimum(field, visibility)
    return field


def project_patches(
    vertices, triangles, normals, camera, polygon, *, facing=0.16, visibility=None
):
    """Cut reference-marked regions on the facing part of an indexed carrier mesh."""
    field = projected_panel_field(
        vertices, normals, camera, polygon, facing=facing, visibility=visibility
    )
    return cut(vertices, triangles, field)


def merge_panel_fields(vertices, triangles, fields, *, minimum_area=0.0):
    """Join observations of the same physical panel before clipping and thickening.

    Occluded regions in one view can be supported by another view.
    minimum_area is expressed in squared world units and removes tiny islands.
    """
    fields = np.asarray(fields, float)
    if (
        fields.ndim != 2
        or not len(fields)
        or fields.shape[1] != len(vertices)
        or minimum_area < 0
    ):
        raise ValueError("expected compatible observation fields")
    patches = cut(vertices, triangles, fields.max(0))
    result = []
    for patch in patches:
        a, b, c = patch.points[patch.faces].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() * 0.5
        if area >= minimum_area:
            result.append(patch)
    return result


def fitted_clearance(
    points,
    faces,
    directions,
    support,
    support_faces,
    *,
    gap=0.003,
    reach=0.03,
    stretch=0.12,
    max_displacement=0.015,
    pins=None,
):
    """Apply existing native contact and edge relaxation to a fitted carrier.

    Use an outward-oriented side and an appropriate support snapshot. A garment
    opening or unsewn neighboring piece requires its own boundary constraints.
    """
    from .native_drape import outward, relax_contact
    from .surface_fields import surface_tree

    p = np.asarray(points, float)
    f = np.asarray(faces, int)
    if max_displacement <= 0:
        raise ValueError("expected a positive correction budget")
    tree = surface_tree(np.asarray(support, float), np.asarray(support_faces, int))

    def bounded(q):
        d = q - p
        return p + d * np.minimum(
            1,
            max_displacement
            / np.maximum(1e-12, np.linalg.norm(d, axis=1, keepdims=True)),
        )

    def project(q):
        return bounded(
            outward(
                bounded(q), directions, tree, gap=gap, reach=reach, faces=f, passes=2
            )
        )

    result, report = relax_contact(
        p, p, f, project, pins=pins, stretch=stretch, passes=6
    )
    result = bounded(result)
    report["max_displacement"] = float(
        np.linalg.norm(result - p, axis=1).max(initial=0)
    )
    report["at_budget"] = int(
        (np.linalg.norm(result - p, axis=1) >= max_displacement * 0.999).sum()
    )
    return result, report


def panel_shell(patch, carrier_normals, *, thickness, gap=0):
    """Build a closed panel along interpolated carrier normals with a bounded offset.

    Exact face-normal mitres can diverge on sliver triangles from polygon clipping.
    Carry the smooth normals across the clipping correspondence instead.
    """
    if not np.isfinite([thickness, gap]).all() or thickness <= 0 or gap < 0:
        raise ValueError("expected positive thickness and nonnegative gap")
    normal = patch.sample(carrier_normals)
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    if np.any(length < 1e-8):
        raise ValueError("zero interpolated carrier normal")
    normal /= length
    outer = patch.points + normal * (gap + thickness)
    inner = patch.points + normal * gap
    faces, groups = shell_topology(patch.faces, len(patch.points))
    return np.vstack([outer, inner]), faces, groups


class Projector:
    def __init__(self, vertices, triangles, camera):
        from mathutils.bvhtree import BVHTree

        self.camera = np.asarray(camera, float)
        axis = np.cross(self.camera[1, :3], self.camera[0, :3])
        self.axis = axis / np.linalg.norm(axis)
        self.inverse = np.linalg.pinv(self.camera[:, :3])
        self.distance = float(np.max(np.linalg.norm(vertices, axis=1))) + 0.5
        self.tree = BVHTree.FromPolygons(
            vertices.tolist(), triangles.tolist(), all_triangles=True
        )

    def hit(self, pixel):
        from mathutils import Vector

        line = self.inverse @ (np.asarray(pixel, float) - self.camera[:, 3])
        point, normal, _, _ = self.tree.ray_cast(
            Vector(line + self.distance * self.axis),
            Vector(-self.axis),
            2 * self.distance,
        )
        if point is None:
            return None
        return np.array(point), np.array(normal)

    def path(self, pixel_path, *, step=2.5, lift=0):
        """Trace a polyline in image space and recover its three-dimensional curve."""
        sampled = resample(pixel_path, step)
        hits = [self.hit(p) for p in sampled]
        output = []
        segment = []
        for hit in hits:
            if hit is None:
                if len(segment) > 1:
                    output.append(np.asarray(segment))
                segment = []
            else:
                p, n = hit
                segment.append(p + lift * n)
        if len(segment) > 1:
            output.append(np.asarray(segment))
        return output

    def visible_margin(self, points, *, tolerance=0.002):
        """Ray-test projected carrier vertices instead of discarding oblique normals."""
        points = np.asarray(points, float)
        xy = points @ self.camera[:, :3].T + self.camera[:, 3]
        depth = points @ self.axis
        values = np.full(len(points), -tolerance)
        for i, pixel in enumerate(xy):
            hit = self.hit(pixel)
            if hit is not None:
                values[i] = tolerance - max(0, hit[0] @ self.axis - depth[i])
        return values

    def taut_path(self, pixel_path, *, step=2.5, clearance=0.003, iterations=140):
        """Recover a tensioned curve over the observed surface.

        The orthographic clearance is unilateral. Valleys are bridged, while
        contacted peaks remain constraints. Inspect full swept cable collisions separately.
        """
        pixels = resample(pixel_path, step)
        base = (pixels - self.camera[:, 3]) @ self.inverse.T
        hits = [self.hit(pixel) for pixel in pixels]
        depths = np.array([h[0] @ self.axis if h is not None else np.nan for h in hits])
        if not np.isfinite(depths[[0, -1]]).all():
            raise ValueError("endpoint does not touch carrier")
        d = taut_depth(depths, clearance=clearance, iterations=iterations)
        return base + d[:, None] * self.axis


def taut_depth(depth, *, clearance=0.003, iterations=140):
    """Constrained relaxation of a 1D projected depth profile with attached ends."""
    floor = np.asarray(depth, float) + clearance
    if (
        floor.ndim != 1
        or len(floor) < 2
        or not np.isfinite(floor[[0, -1]]).all()
        or clearance < 0
        or iterations < 1
    ):
        raise ValueError("expected valid endpoints and nonnegative clearance")
    d = np.linspace(floor[0], floor[-1], len(floor))
    floor = np.where(np.isfinite(floor), floor, -np.inf)
    d = np.maximum(d, floor)
    for _ in range(iterations):
        d[1:-1] = np.maximum(floor[1:-1], (d[:-2] + 2 * d[1:-1] + d[2:]) * 0.25)
    return d


def resample(points, step):
    """Uniform arc-length samples, preserving endpoints."""
    p = np.asarray(points, float)
    if p.ndim != 2 or len(p) < 2 or step <= 0:
        raise ValueError("invalid polyline or sampling step")
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if lengths[-1] <= 1e-10:
        raise ValueError("collapsed polyline")
    arc = np.linspace(0, lengths[-1], max(2, int(np.ceil(lengths[-1] / step)) + 1))
    return np.stack([np.interp(arc, lengths, a) for a in p.T], axis=1)


def stitch_segments(path, spacing=0.003, fraction=0.67):
    """Separate stitch segments measured along a projected curve in world units."""
    p = np.asarray(path, float)
    if not 0 < fraction < 1 or spacing <= 0:
        raise ValueError("invalid stitch pitch")
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    begin = np.arange(spacing * 0.3, d[-1] - spacing * fraction, spacing)
    if not len(begin):
        return np.empty((0, 2, 3))
    arc = np.column_stack((begin, begin + spacing * fraction))
    return np.stack([np.interp(arc, d, q) for q in p.T], axis=-1)
