"""Transport a connected sculpt with a smooth ambient velocity field."""
import numpy as np
from scipy.spatial import cKDTree
from .quality import inspect_surface


def sculpt_flow(vertices, triangles, velocity, *, steps=8, radius, retries=6, **limits):
    """Integrate a mesh-unit velocity, relaxing only around failed triangles.

    Midpoint stepping. The radius is a Euclidean support distance, also
    affecting near-coincident sheets. Returns vertices, retention, audit.
    Raises on unresolved stretch/inversion; does not detect self-intersections.
    """
    p = np.asarray(vertices, float)
    if (not isinstance(steps, int) or steps < 1 or not isinstance(retries, int)
            or retries < 0 or not np.isfinite(radius) or radius <= 0):
        raise ValueError("Expected positive steps and radius and nonnegative retries")

    def speed(x):
        v = np.asarray(velocity(x), float)
        if v.shape != x.shape or not np.isfinite(v).all():
            raise ValueError("Invalid velocity")
        return v / steps

    x = p.copy()
    for _ in range(steps):
        x += speed(x + .5 * speed(x))
    delta = x - p
    retention = np.ones(len(p))
    for iteration in range(retries + 1):
        q = p + delta * retention[:, None]
        report = inspect_surface(p, q, triangles, strict=False, **limits)
        if report["within_bounds"]:
            return q, retention, report
        if iteration == retries:
            break
        bad = [np.ravel(report[k]).astype(int)
               for k in ("bad_edges", "bad_triangles", "bad_pairs")]
        if report.get("bad_stretch_ids"):
            bad.append(np.asarray(triangles)[report["bad_stretch_ids"]].ravel())
        centers = np.unique(np.concatenate(bad))
        distance = cKDTree(p[centers]).query(p, distance_upper_bound=radius)[0]
        t = np.minimum(distance / radius, 1.)
        retention *= .70 + .30 * t*t*(3.-2.*t)
    raise ValueError("Local sculpt still outside surface bounds")

