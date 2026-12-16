"""Parametric flat panels with matching 3D placement, stitches and Blender cloth."""

import numpy as np
from .freeform import sheet


class Pattern:
    def __init__(self):
        self.parts = {}
        self.stitches = set()
        self.count = 0

    def panel(self, name, flat, placed, flip=False):
        flat = np.asarray(flat, float)
        placed = np.asarray(placed, float)
        if (
            name in self.parts
            or flat.shape != placed.shape[:2] + (2,)
            or not np.isfinite(flat).all()
        ):
            raise ValueError("expected unique name and corresponding XY/XYZ grids")
        points, faces, uv = sheet(placed)
        ids = np.arange(self.count, self.count + len(points)).reshape(flat.shape[:2])
        rest = np.column_stack((flat.reshape(-1, 2), np.zeros(len(points))))
        for data in (rest, points):
            a, b, c, d = data[faces].transpose(1, 0, 2)
            if np.any(np.linalg.norm(np.cross(b - a, d - a), axis=1) < 1e-12):
                raise ValueError("degenerate panel")
        self.parts[name] = (
            ids,
            rest,
            points,
            faces[:, ::-1] + self.count if flip else faces + self.count,
            uv,
        )
        self.count += len(points)
        return ids

    def sew(self, left, right, reverse=False):
        a, b = np.asarray(left), np.asarray(right)
        if (
            a.ndim != 1
            or not a.size
            or a.shape != b.shape
            or a.dtype.kind not in "iu"
            or b.dtype.kind not in "iu"
        ):
            raise ValueError("pair equal length vertex sequences")
        if reverse:
            b = b[::-1]
        pairs = set()
        for i, j in zip(a, b):
            if min(i, j) < 0 or max(i, j) >= self.count or i == j:
                raise ValueError("invalid stitch")
            pairs.add(tuple(sorted((int(i), int(j)))))
        self.stitches.update(pairs)

    def arrays(self):
        _, rest, xyz, faces, uv = zip(*self.parts.values())
        edges = np.array(sorted(self.stitches), int).reshape(-1, 2)
        f = np.vstack(faces)
        surface = {
            tuple(sorted(pair))
            for pair in zip(f.ravel(), np.roll(f, -1, axis=1).ravel())
        }
        if surface & self.stitches:
            raise ValueError("stitch coincides with structural edge")
        return np.vstack(rest), np.vstack(xyz), f, edges, np.vstack(uv)

    def cloth(
        self, name, pins, quality=8, clearance=0.006, force=6.0, self_collision=True
    ):
        import bpy

        rest, p, f, e, uv = self.arrays()
        me = bpy.data.meshes.new(name)
        me.from_pydata(p.tolist(), e.tolist(), f.tolist())
        me.update()
        me.uv_layers.new().data.foreach_set("uv", uv[f].astype("f").ravel())
        ob = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(ob)
        ob.shape_key_add(name="Basis")
        flat = ob.shape_key_add(name="Pattern")
        flat.data.foreach_set("co", rest.astype("f").ravel())
        group = ob.vertex_groups.new(name="Pins")
        for i, w in pins.items():
            group.add([int(i)], float(w), "REPLACE")
        mod = ob.modifiers.new("Tailoring", "CLOTH")
        cfg = mod.settings
        cfg.quality = quality
        cfg.rest_shape_key = flat
        flat.value = 0.0
        cfg.vertex_group_mass = group.name
        cfg.use_sewing_springs = True
        cfg.sewing_force_max = force
        coll = mod.collision_settings
        coll.use_collision = True
        coll.use_self_collision = self_collision
        coll.self_distance_min = clearance
        coll.distance_min = clearance
        return ob, mod

    def join(self, positions):
        """Average stitched equivalence classes for a separate smooth presentation mesh."""
        _, _, faces, edges, _ = self.arrays()
        p = np.asarray(positions, float)
        if p.shape != (self.count, 3) or not np.isfinite(p).all():
            raise ValueError("invalid positions")
        ids = np.arange(self.count)
        for i, j in edges:
            if ids[i] != ids[j]:
                ids[ids == ids[j]] = ids[i]
        _, inv = np.unique(ids, return_inverse=True)
        inv = inv.ravel()
        out = np.zeros((inv.max() + 1, 3))
        np.add.at(out, inv, p)
        out /= np.bincount(inv)[:, None]
        return out, inv[faces], inv


def static_layer(objects, name="Settled layer", clearance=0.004, friction=7):
    """Isolate evaluated meshes as one-way collision proxies in a dedicated collection."""
    import bpy

    scene = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    group = bpy.data.collections.new(name)
    scene.collection.children.link(group)
    for obj in objects:
        evaluated = obj.evaluated_get(deps)
        data = bpy.data.meshes.new_from_object(evaluated, depsgraph=deps)
        proxy = bpy.data.objects.new(name + " " + obj.name, data)
        group.objects.link(proxy)
        proxy.matrix_world = evaluated.matrix_world.copy()
        proxy.display_type = "WIRE"
        proxy.hide_render = True
        proxy.modifiers.new("Contact", "COLLISION")
        proxy.collision.thickness_outer = clearance
        proxy.collision.cloth_friction = friction
    bpy.context.view_layer.update()
    return group


def settle(ob, modifier, colliders, frames, *, name="Settled cloth"):
    """Run a sequential native solve and freeze its evaluated result without losing UVs."""
    import bpy

    s = bpy.context.scene
    if frames < 2:
        raise ValueError("expected at least two frames")
    modifier.collision_settings.collection = colliders
    start = s.frame_start
    end = start + frames - 1
    s.frame_end = max(s.frame_end, end)
    modifier.point_cache.frame_start = start
    modifier.point_cache.frame_end = end
    for f in range(start, end + 1):
        s.frame_set(f)
        deps = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(deps)
        if len(ev.data.vertices) != len(ob.data.vertices):
            raise ValueError("freeze before subdivision")
    data = bpy.data.meshes.new_from_object(ev, depsgraph=deps)
    pos = np.empty(len(data.vertices) * 3, "f")
    data.vertices.foreach_get("co", pos)
    if not np.isfinite(pos).all():
        raise ValueError("invalid cloth solve")
    result = bpy.data.objects.new(name, data)
    result.matrix_world = ev.matrix_world.copy()
    bpy.context.collection.objects.link(result)
    return result


def crossing_faces(outer, inner):
    """Return evaluated polygon pairs crossing in world space, including finishing modifiers."""
    import bpy
    from mathutils.bvhtree import BVHTree

    deps = bpy.context.evaluated_depsgraph_get()

    def tree(obj):
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        try:
            matrix = ev.matrix_world
            return BVHTree.FromPolygons(
                [matrix @ p.co for p in me.vertices],
                [p.vertices[:] for p in me.polygons],
            )
        finally:
            ev.to_mesh_clear()

    return tree(outer).overlap(tree(inner))


def collision_surface(objects):
    """Snapshot evaluated geometry in world coordinates. No dependency on proxy normals."""
    import bpy
    from mathutils.bvhtree import BVHTree

    deps = bpy.context.evaluated_depsgraph_get()
    verts, faces = [], []
    for obj in objects:
        ev = obj.evaluated_get(deps)
        mesh = ev.to_mesh()
        try:
            offset = len(verts)
            mat = ev.matrix_world
            verts.extend(mat @ v.co for v in mesh.vertices)
            faces.extend([offset + i for i in face.vertices] for face in mesh.polygons)
        finally:
            ev.to_mesh_clear()
    if not faces:
        raise ValueError("Empty collision surface")
    return BVHTree.FromPolygons(verts, faces)


def contact_project(points, directions, surface, clearance, reach):
    """Project to first visible skin from outside. Directions specify which side is outer."""
    from mathutils import Vector
    from .freeform import unit

    p = np.array(points, float, copy=True)
    n = unit(np.broadcast_to(directions, p.shape))
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or not 0 < clearance < reach
    ):
        raise ValueError("Expected finite XYZ and 0 < clearance < reach")
    for i, (point, direction) in enumerate(zip(p, n)):
        ray = Vector(direction)
        origin = Vector(point) + ray * reach
        hit, _, _, depth = surface.ray_cast(origin, -ray, reach + clearance)
        if hit is not None:
            p[i] += direction * max(0, reach - depth + clearance)
        # Account for oblique surfaces, where axial gap overstates physical separation.
        for _ in range(5):
            q = Vector(p[i])
            near, _, _, d = surface.find_nearest(q, clearance)
            if near is None or d >= clearance - 1e-6:
                break
            axis = (q - near).normalized()
            if axis.dot(ray) < 0:
                axis = ray
            p[i] += np.asarray(axis) * (clearance - d)
    return p


def fit_layer(outer, reference, obstacles, *, gap, reach, passes=10, relax=0.52):
    """Create a new static layer. Reference supplies outward normals on the same topology.
    Reject intersecting evaluated results and leave the original untouched.
    """
    import bpy
    from .freeform import unit

    if passes < 1 or not 0 <= relax <= 1:
        raise ValueError("invalid relaxation")
    if outer.data.shape_keys:
        raise ValueError("settle shape keys before projection")
    if len(reference.data.vertices) != len(outer.data.vertices) or [
        e.vertices[:] for e in reference.data.edges
    ] != [e.vertices[:] for e in outer.data.edges]:
        raise ValueError("reference topology mismatch")
    obstacles = list(obstacles)
    surface = collision_surface(obstacles)
    ref = reference.matrix_world.to_3x3().inverted().transposed()
    n = unit([ref @ v.normal for v in reference.data.vertices])
    p = np.array([outer.matrix_world @ v.co for v in outer.data.vertices])
    edges = np.array([e.vertices[:] for e in outer.data.edges])
    a, b = np.vstack([edges, edges[:, ::-1]]).T
    degree = np.bincount(a, minlength=len(p))
    if np.any(degree == 0):
        raise ValueError("loose vertices")

    def mean(q):
        avg = np.zeros_like(q)
        np.add.at(avg, a, q[b])
        return avg / degree[:, None]

    for _ in range(3):
        n = unit(n + mean(n))
    # Relax displacements along boundary chains without eroding the cut outline.
    rest = np.array([reference.matrix_world @ v.co for v in reference.data.vertices])
    counts = np.bincount(
        [loop.edge_index for loop in outer.data.loops], minlength=len(edges)
    )
    boundary = edges[counts == 1]
    ba, bb = np.vstack([boundary, boundary[:, ::-1]]).T
    bd = np.bincount(ba, minlength=len(p))
    for i in range(passes):
        delta = mean(p) - p
        shift = p - rest
        smooth = np.zeros_like(p)
        np.add.at(smooth, ba, shift[bb] - shift[ba])
        delta[bd > 0] = smooth[bd > 0] / bd[bd > 0, None]
        p += relax * delta
        if i % 3 == 0 or i == passes - 1:
            p = contact_project(p, n, surface, gap, reach)
    result = outer.copy()
    result.data = outer.data.copy()
    bpy.context.collection.objects.link(result)
    try:
        inv = np.array(outer.matrix_world.inverted())
        local = p @ inv[:3, :3].T + inv[:3, 3]
        result.data.vertices.foreach_set("co", local.astype("f").ravel())
        result.data.update()
        bpy.context.view_layer.update()
        finished = collision_surface([result])
        if finished.overlap(finished):
            raise ValueError("self-intersections after finishing")
        hits = finished.overlap(surface)
        if hits:
            raise ValueError(f"{len(hits)} residual face pairs after finishing")
        return result
    except Exception:
        data = result.data
        bpy.data.objects.remove(result, do_unlink=True)
        bpy.data.meshes.remove(data)
        raise
