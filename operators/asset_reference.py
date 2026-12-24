"""Calibrated orthographic depth carving and independent delivery topology."""

import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter
from .reference_volume import View
from .reference_shape import Observation
from .space import surface
from .surface_finish import fair


def structure(camera, depth, normal, rgb, mask, *, jump):
    import cv2

    view = View(mask, camera)
    mask = view.mask
    rgb = np.asarray(rgb)
    if (
        rgb.shape != (*mask.shape, 3)
        or not np.isfinite(rgb).all()
        or rgb.min() < 0
        or rgb.max() > 1
    ):
        raise ValueError("expected normalized RGB")
    depth = np.asarray(depth, float)
    if jump <= 0 or not np.isfinite(depth[view.mask]).all():
        raise ValueError("invalid masked depth")
    z = np.where(mask, depth, -np.inf)
    span = maximum_filter(z, 3) + maximum_filter(np.where(mask, -depth, -np.inf), 3)
    border = (
        cv2.morphologyEx(
            view.mask.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")
        )
        > 0
    )
    edge = (span > jump) & mask
    ink = cv2.Canny(np.clip(rgb * 255, 0, 255).astype("uint8"), 50, 125) > 0
    tags = np.select([border, edge, ink & mask], [3, 2, 1], 0).astype("uint8")
    trust = np.where(edge, 0.15, 1.0) * mask
    return Observation(view, depth, normal, trust), tags


def carve(observations, lo, hi, *, resolution=160):
    """Intersect measured free space. Avoid interpolating across foreground jumps."""
    if not 24 <= resolution <= 320 or len(observations) < 2:
        raise ValueError("invalid reconstruction grid")
    pitch = max(np.asarray(hi) - lo) / (resolution - 1)
    obs = [
        (o.view, maximum_filter(np.where(o.view.mask, o.depth, -np.inf), 3))
        for o in observations
    ]

    def field(p):
        out = np.full(p.shape[:-1], -3 * pitch)
        for v, z in obs:
            xy = np.rint(v.pixels(p)).astype(int)
            x, y = xy[..., 0], xy[..., 1]
            h, w = z.shape
            valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
            x = x.clip(0, w - 1)
            y = y.clip(0, h - 1)
            delta = np.where(v.mask[y, x], p @ v.axis - z[y, x], v.distance[y, x])
            out = np.maximum(out, np.where(valid, delta, -np.inf))
        return np.minimum(out, 3 * pitch)

    p, f = surface(field, np.array(lo), np.array(hi), resolution)
    import pymeshlab as ml

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=p, face_matrix=f.astype("i")))
    ms.meshing_remove_connected_component_by_face_number(mincomponentsize=40)
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    m = ms.current_mesh()
    f = m.face_matrix().astype(int)
    return fair(m.vertex_matrix(), f, passes=6), f


def unwrap(p, f, *, faces, size):
    import pymeshlab as ml
    import xatlas

    if faces < 4 or size < 64:
        raise ValueError("invalid delivery limits")
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=p, face_matrix=f.astype("i")))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=faces, preservenormal=True, qualitythr=0.45, autoclean=True
    )
    m = ms.current_mesh()
    points = m.vertex_matrix()
    tri = m.face_matrix()
    atlas = xatlas.Atlas()
    atlas.add_mesh(points.astype("f"), tri.astype("uint32"))
    pack = xatlas.PackOptions()
    pack.padding = 5
    pack.resolution = size
    atlas.generate(pack_options=pack)
    remap, indices, uv = atlas[0]
    if not np.array_equal(remap[indices], tri):
        raise ValueError("atlas changed corner order")
    return points, tri, uv[indices]


def relief(observation, *, radius=3, detail=0.85):
    """Attenuate high-frequency normal residuals separately from broad normals."""
    from dataclasses import replace

    if radius <= 0 or not 0 <= detail <= 1:
        raise ValueError("invalid bands")
    n = observation.normals

    def unit(q):
        return q / np.maximum(1e-8, np.linalg.norm(q, axis=2, keepdims=True))

    broad = unit(
        gaussian_filter(n * observation.confidence[..., None], (radius, radius, 0))
    )
    return replace(observation, normals=unit(broad + detail * (n - broad)))


def transfer(p, f, uv, high, tri, observations, channels, *, size, tolerance):
    """Bake normalized RGB, roughness, metal and emission from registered passes."""
    from dataclasses import replace
    from .reference_bake import bake, bake_normals
    from .reference_volume import normals
    from .surface_edit.triangle_feedback import raster

    if len(observations) != len(channels) or not observations:
        raise ValueError("need paired observations")
    hn = normals(high, tri)
    inputs = []
    detail = []
    for ob, values in zip(observations, channels):
        v = ob.view
        if values.shape != (*v.mask.shape, 8) or not np.isfinite(values).all():
            raise ValueError("expected eight registered channels")
        xy, i, w = raster(high, tri, np.vstack([v.camera, [0, 0, 0, 1]]), v.mask.shape)
        x, y = xy.T
        pos = np.einsum("ij,ijk->ik", w, high[tri[i]])
        hnorm = np.einsum("ij,ijk->ik", w, hn[tri[i]])
        frame = np.vstack((v.camera[:, :3] / v.scale[:, None], -v.axis))
        q = hnorm @ frame.T
        trust = np.zeros_like(ob.confidence)
        trust[y, x] = (
            np.clip(1 - abs(pos @ v.axis - ob.depth[y, x]) / tolerance, 0, 1)
            * ob.confidence[y, x]
        )
        # High mesh provides a normal fallback where measured detail is unreliable.
        combined = relief(ob).normals.copy()
        combined[y, x] = q * 0.18 + combined[y, x] * 0.82
        detail.append(replace(ob, normals=combined, confidence=trust))
        inputs.append((v, np.dstack((values, trust)).astype("f"), ob.priority))
    atlas, _, stats = bake(
        p,
        f,
        uv,
        inputs,
        size=size,
        tolerance=tolerance,
        defaults=(0.14, 0.14, 0.14, 0.6, 0, 0, 0, 0),
    )
    result = bake_normals(p, f, uv, detail, size=size, tolerance=tolerance, strength=1)
    return atlas, result, stats


def build(records, lo, hi, *, jump, resolution=160, faces=24000, size=1024, tolerance):
    """Each record holds camera, depth, normal, mask and eight PBR channels."""
    observations = []
    tags = []
    maps = []
    for item in records:
        channels = np.asarray(item["channels"], float)
        o, tag = structure(
            item["camera"],
            item["depth"],
            item["normal"],
            channels[..., :3],
            item["mask"],
            jump=jump,
        )
        observations.append(o)
        tags.append(tag)
        maps.append(channels)
    high, tri = carve(observations, lo, hi, resolution=resolution)
    p, f, uv = unwrap(high, tri, faces=faces, size=size)
    atlas, n, report = transfer(
        p, f, uv, high, tri, observations, maps, size=size, tolerance=tolerance
    )
    return dict(
        high=(high, tri),
        positions=p,
        faces=f,
        uv=uv,
        channels=atlas,
        normal=n,
        report=report,
        features=tags,
    )
