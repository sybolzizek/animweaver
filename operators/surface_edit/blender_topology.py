"""Blender object-mode topology operations. Mesh-local coordinates, baked meshes."""

from collections import Counter
from contextlib import contextmanager
import bmesh
import numpy as np
from mathutils.bvhtree import BVHTree


@contextmanager
def _edit(mesh):
    if mesh.is_editmode or mesh.shape_keys:
        raise ValueError("supply an object-mode baked copy")
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.normal_update()
        before = sum(not e.is_manifold and not e.is_boundary for e in bm.edges)
        yield bm
        bm.normal_update()
        if any(not f.calc_area() > 0 for f in bm.faces):
            raise ValueError("degenerate faces")
        if sum(not e.is_manifold and not e.is_boundary for e in bm.edges) > before:
            raise ValueError("nonmanifold junction")
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def _boundary(faces):
    directed = Counter(
        (i, j) for face in faces for i, j in zip(face, face[1:] + face[:1])
    )
    if not directed or max(directed.values()) > 1:
        raise ValueError("duplicate directed edge")
    rim = {(i, j) for i, j in directed if (j, i) not in directed}
    if not rim or len({i for i, j in rim}) != len(rim):
        raise ValueError("expected disjoint boundary cycles")
    links = {}
    for i, j in directed:
        links.setdefault(i, set()).add(j)
        links.setdefault(j, set()).add(i)
    pending = list({i for i, j in rim})
    while pending:
        v = pending.pop()
        pending.extend(links.pop(v, ()))
    if links:
        raise ValueError("detached closed component")
    return rim


def replace_patch(mesh, remove, points, faces, stitch, *, rest=None, max_distance=None):
    """Replace selected faces. stitch maps patch rim IDs to original vertex IDs.

    rest is the unlifted patch used for interpolation. Loop data is sampled on
    the incident side of each seam. Material and face data use the rest centroid.
    """
    p = np.asarray(points, float)
    r = p if rest is None else np.asarray(rest, float)
    faces = [list(t) for t in faces]
    remove = set(remove)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or r.shape != p.shape
        or not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or not remove
        or min(remove) < 0
        or max(remove) >= len(mesh.polygons)
        or any(len(t) < 3 or len(set(t)) != len(t) for t in faces)
        or {i for t in faces for i in t} != set(range(len(p)))
    ):
        raise ValueError("invalid replacement geometry")
    rim = _boundary(faces)
    if set(stitch) != {i for i, j in rim} or len(set(stitch.values())) != len(stitch):
        raise ValueError("expected bijective boundary mapping")
    old = _boundary([list(mesh.polygons[i].vertices) for i in remove])
    if {(stitch[i], stitch[j]) for i, j in rim} != old:
        raise ValueError("boundary connectivity or winding differs")
    with _edit(mesh) as bm:
        bm.faces.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        src = [bm.faces[i] for i in sorted(remove)]
        tree = BVHTree.FromPolygons(
            [v.co for v in bm.verts], [[v.index for v in f.verts] for f in src]
        )
        worst = 0.0

        def sample(x):
            nonlocal worst
            hit, _, i, d = tree.find_nearest(x)
            if hit is None or (max_distance is not None and d > max_distance):
                raise ValueError("missing surface correspondence")
            worst = max(worst, d)
            return src[i], hit

        boundary = {i: bm.verts[j] for i, j in stitch.items()}
        verts = []
        for i, x in enumerate(r):
            if i in stitch:
                v = boundary[i]
                if not np.allclose(v.co, p[i], atol=1e-7, rtol=1e-6):
                    raise ValueError("boundary would move")
            else:
                face, hit = sample(x)
                v = bm.verts.new(hit)
                v.copy_from_face_interp(face)
            verts.append(v)
        # Read attributes before removing any source faces, including unchanged quads.
        samples = []
        for t in faces:
            center = r[t].mean(0)
            face, _ = sample(center)
            samples.append(
                (face, [sample(r[i] + (center - r[i]) * 1e-4)[0] for i in t])
            )
        # Duplicate source mesh keeps original UV/custom-data charts alive.
        geom = set(src)
        for f in src:
            geom.update(f.edges)
            geom.update(f.verts)
        duplicate = bmesh.ops.duplicate(bm, geom=list(geom))
        refs = duplicate["face_map"]
        try:
            records = [(refs[f], [refs[g] for g in loops]) for f, loops in samples]
            original_edges = {e for f in src for e in f.edges}
            bmesh.ops.delete(bm, geom=src, context="FACES_ONLY")
            for v, x in zip(verts, r):
                v.co = x
            new = []
            for t, (ref, charts) in zip(faces, records):
                face = bm.faces.new([verts[i] for i in t], ref)

                face.material_index = ref.material_index
                face.smooth = ref.smooth
                for loop, chart in zip(face.loops, charts):
                    loop.copy_from_face_interp(chart, False, False)
                new.append(face)
            for i, v in enumerate(verts):
                v.co = p[i] if i not in stitch else mesh.vertices[stitch[i]].co
            loose = [e for e in original_edges if e.is_wire]
            if loose:
                bmesh.ops.delete(bm, geom=loose, context="EDGES")
            bm.normal_update()
            if any(
                not e.is_contiguous for f in new for e in f.edges if not e.is_boundary
            ):
                raise ValueError("inconsistent winding")
            if any(not v.is_manifold for v in verts):
                raise ValueError("nonmanifold replacement")
            for e in {e for f in new for e in f.edges}:
                if len(e.link_loops) != 2:
                    continue
                x, y = e.link_loops
                for layer in bm.loops.layers.uv.values():
                    if (x[layer].uv - y.link_loop_next[layer].uv).length > 1e-5 or (
                        y[layer].uv - x.link_loop_next[layer].uv
                    ).length > 1e-5:
                        e.seam = True
                        break
            bm.verts.index_update()
            return dict(
                removed=len(src),
                added=len(new),
                stitched=len(stitch),
                vertex_ids=[v.index for v in verts],
                max_distance=worst,
            )
        finally:
            bmesh.ops.delete(
                bm,
                geom=[
                    v for v in duplicate["geom"] if isinstance(v, bmesh.types.BMVert)
                ],
                context="VERTS",
            )


def adaptive_refine(
    mesh,
    *,
    target,
    signal=None,
    curvature=1.0,
    levels=2,
    budget=None,
    signal_only=False,
):
    """Bisect long edges. Higher per-vertex signal and dihedral angle reduce target size."""
    if (
        not np.isfinite([target, curvature]).all()
        or target <= 0
        or curvature < 0
        or levels < 1
    ):
        raise ValueError("invalid refinement parameters")
    w = np.zeros(len(mesh.vertices)) if signal is None else np.asarray(signal, float)
    if w.shape != (len(mesh.vertices),) or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("expected finite nonnegative point signal")
    counts = []
    with _edit(mesh) as bm:
        if budget is not None and budget < len(bm.verts):
            raise ValueError("vertex budget exceeded")
        layer = bm.verts.layers.float.new("aw_refine_temp")
        for v in bm.verts:
            v[layer] = w[v.index]
        for _ in range(levels):
            bm.normal_update()
            edges = []
            for e in bm.edges:
                if signal_only and min(v[layer] for v in e.verts) <= 0:
                    continue
                bend = e.calc_face_angle(0.0) if curvature else 0.0
                scale = 1 + curvature * bend + sum(v[layer] for v in e.verts) / 2
                if e.calc_length() * scale > target:
                    edges.append(e)
            if not edges:
                break
            bmesh.ops.subdivide_edges(
                bm, edges=edges, cuts=1, use_grid_fill=True, smooth=0.0
            )
            if budget is not None and len(bm.verts) > budget:
                raise ValueError("vertex budget exceeded")
            counts.append(len(edges))
        bm.verts.layers.float.remove(layer)
        return dict(split_edges=counts, vertices=len(bm.verts))
