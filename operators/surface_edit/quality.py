import numpy as np


def _points(value, name, dimension=3):
    p = np.asarray(value, dtype=float)
    if p.ndim != 2 or p.shape[1] != dimension or not np.isfinite(p).all():
        raise ValueError(name + " requires finite Nx" + str(dimension) + " points")
    return p


def _ids(value, count, name):
    a = np.asarray(value)
    if (
        a.ndim != 1
        or not np.issubdtype(a.dtype, np.integer)
        or np.any(a < 0)
        or np.any(a >= count)
        or len(np.unique(a)) != len(a)
    ):
        raise ValueError(name + " requires distinct in-range integer indices")
    return a.astype(int)


def inspect_surface(
    rest,
    result,
    faces,
    *,
    min_edge_ratio=0.35,
    max_edge_ratio=2.5,
    min_area_ratio=0.20,
    min_normal_dot=0.0,
    thickness_pairs=(),
    min_thickness_ratio=0.7,
    strict=True,
    stretch_bounds=None,
    return_fields=False,
):
    """Reject collapsed/reversed sampled triangles, edges and supplied thicknesses.

    This is not a global self-intersection/collision proof. Face normal rotation
    is measured against rest, so large intended bends may need different bounds.
    """
    p = _points(rest, "Rest geometry")
    q = _points(result, "Result geometry")
    if p.shape != q.shape:
        raise ValueError("Surface correspondence changed")
    if (
        not 0 < min_edge_ratio <= 1 <= max_edge_ratio
        or not 0 < min_area_ratio <= 1
        or not -1 <= min_normal_dot <= 1
        or not 0 < min_thickness_ratio <= 1
    ):
        raise ValueError("Invalid surface guard bounds")
    if isinstance(faces, np.ndarray) and faces.ndim == 2 and faces.shape[1] == 3:
        t = faces
        if (
            not len(t)
            or not np.issubdtype(t.dtype, np.integer)
            or t.min() < 0
            or t.max() >= len(p)
        ):
            raise ValueError("Invalid triangles")
        e = np.unique(
            np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1),
            axis=0,
        )
    else:
        triangles = []
        edges = set()
        for face in faces:
            ids = _ids(face, len(p), "Face")
            if len(ids) < 3:
                raise ValueError("Face requires at least three vertices")
            triangles.extend(
                (ids[0], ids[k], ids[k + 1]) for k in range(1, len(ids) - 1)
            )
            edges.update(
                tuple(sorted((int(a), int(b)))) for a, b in zip(ids, np.roll(ids, -1))
            )
        if not triangles:
            raise ValueError("Surface requires faces")
        t = np.array(triangles)
        e = np.array(sorted(edges))
    a, b = e.T
    edge0 = np.linalg.norm(p[a] - p[b], axis=1)
    if np.any(edge0 < 1e-12):
        raise ValueError("Zero-length source edge")
    ratio = np.linalg.norm(q[a] - q[b], axis=1) / edge0

    def cross(v):
        return np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])

    n0, n1 = cross(p), cross(q)
    l0 = np.linalg.norm(n0, axis=1)
    l1 = np.linalg.norm(n1, axis=1)
    valid = l0 > 1e-14
    if not valid.any():
        raise ValueError("No nondegenerate source triangles")
    area = l1[valid] / l0[valid]
    dot = np.sum(n0[valid] * n1[valid], axis=1) / np.maximum(
        l0[valid] * l1[valid], 1e-30
    )
    pairs = np.asarray(thickness_pairs)
    thickness = np.ones(1)
    if pairs.size:
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or not np.issubdtype(pairs.dtype, np.integer)
            or np.any(pairs < 0)
            or np.any(pairs >= len(p))
        ):
            raise ValueError("Thickness pairs require in-range integer index pairs")
        v = p[pairs[:, 1]] - p[pairs[:, 0]]
        length = np.linalg.norm(v, axis=1)
        if np.any(length < 1e-12):
            raise ValueError("Thickness pair has zero source thickness")
        thickness = np.sum((q[pairs[:, 1]] - q[pairs[:, 0]]) * v, axis=1) / length**2
    report = {
        "edge_ratio_min": float(ratio.min()),
        "edge_ratio_max": float(ratio.max()),
        "area_ratio_min": float(area.min()),
        "normal_dot_min": float(dot.min()),
        "signed_thickness_ratio_min": float(thickness.min()),
        "thickness_pair_count": int(pairs.size // 2),
        "scope": "source edges, fan triangles and supplied signed thickness pairs; not global intersections or likeness",
    }
    report.update(
        degenerate_source_count=int((~valid).sum()),
        bad_edges=e[(ratio < min_edge_ratio) | (ratio > max_edge_ratio)].tolist(),
        bad_triangles=t[valid][
            (area < min_area_ratio) | (dot < min_normal_dot)
        ].tolist(),
        bad_pairs=pairs[thickness < min_thickness_ratio].tolist() if pairs.size else [],
    )
    if return_fields:
        if not valid.all():
            raise ValueError(
                "Per-triangle fields require nondegenerate source triangles"
            )
        report["fields"] = dict(area_ratio=area, normal_dot=dot, triangles=t)
    if stretch_bounds is not None or return_fields:
        low, high = stretch_bounds if stretch_bounds is not None else (0.0, np.inf)
        if stretch_bounds is not None and (
            not 0 < low <= 1 <= high or not np.isfinite(high)
        ):
            raise ValueError("Expected finite positive stretch limits around 1")

        # A reference tangent basis from thin QR avoids world-axis dependence.
        def basis(v):
            a, b, c = v[t[valid]].transpose(1, 0, 2)
            return np.stack((b - a, c - a), axis=2)

        R = np.linalg.qr(basis(p), mode="r")
        sigma = np.linalg.svd(basis(q) @ np.linalg.inv(R), compute_uv=False)
        if return_fields:
            report["fields"].update(stretch_max=sigma[:, 0], stretch_min=sigma[:, 1])
        outside = (sigma[:, 0] > high) | (sigma[:, 1] < low)
        report.update(
            stretch_min=float(sigma[:, 1].min()),
            stretch_max=float(sigma[:, 0].max()),
            bad_stretch_ids=np.flatnonzero(valid)[outside].tolist(),
        )
    report["within_bounds"] = not any(
        v for k, v in report.items() if k.startswith("bad_")
    )
    if strict and not report["within_bounds"]:
        raise ValueError(
            "Surface outside bounds: "
            + str(
                {
                    k: v
                    for k, v in report.items()
                    if not k.startswith("bad_") and k != "fields"
                }
            )
        )
    return report
