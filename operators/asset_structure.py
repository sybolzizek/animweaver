"""Local-space construction and relationship fields. No prop-specific geometry."""

import math
import numpy as np
from .surface_finish import edge_finish
from .surface_fields import snapshot, publish
from .surface_transport import Surface


def solid(name, points, faces, material=None, *, parent=None, radius=0):
    import bpy
    import bmesh

    me = bpy.data.meshes.new(name)
    me.from_pydata(points, [], faces)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    for face in bm.faces:
        face.smooth = True
    for edge in bm.edges:
        edge.smooth = edge.is_manifold and edge.calc_face_angle() < 0.52
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    if material:
        me.materials.append(material)
    if radius:
        edge_finish(obj, radius, segments=6)
    return obj


def turn(name, section, material, *, start=0, span=math.tau, segments=128, **kw):
    """Revolve a closed radial/axial polygon. Partial turns are capped."""
    poly = np.asarray(section, float)
    if (
        poly.ndim != 2
        or poly.shape[1] != 2
        or len(poly) < 3
        or min(poly[:, 0]) <= 0
        or not 0 < span <= math.tau
        or segments < 3
        or not np.isfinite(poly).all()
    ):
        raise ValueError("invalid radial section")
    full = span == math.tau
    r, z = poly.T
    t = np.linspace(start, start + span, segments + int(not full), endpoint=not full)[
        :, None
    ]
    p = np.stack(np.broadcast_arrays(np.cos(t) * r, np.sin(t) * r, z), 2).reshape(-1, 3)
    n = len(r)
    f = []
    for i in range(segments):
        a = i * n
        b = ((i + 1) % len(t)) * n
        for j in range(n):
            k = (j + 1) % n
            f.append((a + j, b + j, b + k, a + k))
    if not full:
        f.extend([tuple(range(n)), tuple(range(len(p) - n, len(p)))])
    return solid(name, p.tolist(), f, material, **kw)


def polar(count, radius, *, phase=0, z=0, span=math.tau):
    from mathutils import Matrix

    if count < 1 or radius < 0:
        raise ValueError("invalid array")
    return [
        Matrix.Rotation(phase + span * i / count, 4, "Z")
        @ Matrix.Translation((radius, 0, z))
        for i in range(count)
    ]


def place(source, frames, *, linked=True):
    """Compose placement frames with the prototype's local origin and rotation."""
    import bpy

    results = []
    for frame in frames:
        ob = source.copy()
        if not linked:
            ob.data = source.data.copy()
        bpy.context.collection.objects.link(ob)
        ob.matrix_basis = frame @ source.matrix_basis
        results.append(ob)
    return results


def cut(
    target,
    tool,
    frames,
    *,
    operation="DIFFERENCE",
    self_intersection=False,
    solver="EXACT",
):
    """Batch non-overlapping instances of an evaluated tool in target-local coordinates."""
    import bpy

    if (
        operation not in ("UNION", "DIFFERENCE", "INTERSECT")
        or not frames
        or tool == target
    ):
        raise ValueError("invalid operation")
    deps = bpy.context.evaluated_depsgraph_get()
    mesh = tool.evaluated_get(deps).data
    points = []
    faces = []
    for frame in frames:
        m = frame @ tool.matrix_basis
        base = len(points)
        points.extend(m @ v.co for v in mesh.vertices)
        faces.extend([base + i for i in face.vertices] for face in mesh.polygons)
    cutter = solid("Cut batch", points, faces)
    cutter.matrix_world = target.matrix_world.copy()
    mod = target.modifiers.new("Profile cut", "BOOLEAN")
    mod.operation = operation
    mod.object = cutter
    mod.solver = solver
    mod.use_self = self_intersection
    try:
        with bpy.context.temp_override(object=target, active_object=target):
            bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
            bpy.ops.object.modifier_apply(modifier=mod.name)
    finally:
        if mod in list(target.modifiers):
            target.modifiers.remove(mod)
        data = cutter.data
        bpy.data.objects.remove(cutter, do_unlink=True)
        bpy.data.meshes.remove(data)
    return target


def relation(
    obj,
    neighbors,
    *,
    reach,
    name,
    steps=2,
    material=None,
    refine=False,
    require_hit=False,
):
    """Proximity to specified evaluated material faces, followed by on-surface diffusion."""
    import bpy
    from mathutils.bvhtree import BVHTree
    from .tailoring import collision_surface

    if reach <= 0 or obj in neighbors or obj.modifiers or not neighbors:
        raise ValueError("expected resolved target and separate sources")
    if material is None:
        tree = collision_surface(neighbors)
    else:
        deps = bpy.context.evaluated_depsgraph_get()
        vertices = []
        faces = []
        for other in neighbors:
            ev = other.evaluated_get(deps)
            offset = len(vertices)
            vertices.extend(ev.matrix_world @ v.co for v in ev.data.vertices)
            faces.extend(
                [offset + i for i in f.vertices]
                for f in ev.data.polygons
                if f.material_index < len(ev.material_slots)
                and ev.material_slots[f.material_index].material
                and ev.material_slots[f.material_index].material.original
                == material.original
            )
        if not faces:
            raise ValueError("source material not found")
        tree = BVHTree.FromPolygons(vertices, faces)
    if refine:
        from .surface_finish import refine_static

        scale = max(abs(v) for v in obj.matrix_world.to_scale())
        if not scale:
            raise ValueError("singular target")
        refine_static(obj, spacing=reach / (2 * scale), max_cuts=31)
    p, f = snapshot(obj)
    graph = Surface(p, f)
    x = np.clip(1 - np.array([tree.find_nearest(v)[3] for v in p]) / reach, 0, 1)
    if not x.any():
        import warnings

        message = f"empty contact field {name}: check spacing, reach and source faces"
        if require_hit:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    field = graph.diffuse(graph.area * x * x * (3 - 2 * x), steps) / graph.area
    publish(obj, {name: field})
    return field


def layer(mat, field, *, color, metal, rough, strength=1, frequency=30):
    """Mix a material interface over an existing surface using a named field."""
    t = mat.node_tree
    out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    old = out.inputs["Surface"].links[0].from_socket

    def node(kind, x, y):
        n = t.nodes.new("ShaderNode" + kind)
        n.location = x, y
        return n

    link = t.links.new
    x = out.location.x
    out.location.x += 1200
    attr = node("Attribute", x, -470)
    attr.attribute_name = "aw_" + field
    tex = node("TexNoise", x, -740)
    tex.inputs["Scale"].default_value = frequency
    link(node("TexCoord", x - 200, -800).outputs["Object"], tex.inputs[0])
    mask = node("Math", x + 220, -490)
    mask.operation = "MULTIPLY"
    link(attr.outputs["Fac"], mask.inputs[0])
    link(tex.outputs["Fac"], mask.inputs[1])
    gain = node("Math", x + 440, -490)
    gain.operation = "MULTIPLY"
    gain.use_clamp = True
    link(mask.outputs[0], gain.inputs[0])
    gain.inputs[1].default_value = 2 * strength
    top = node("BsdfPrincipled", x + 590, -80)
    top.inputs["Base Color"].default_value = (*color, 1)
    top.inputs["Metallic"].default_value = metal
    top.inputs["Roughness"].default_value = rough
    mix = node("MixShader", x + 930, 120)
    for i, s in enumerate((gain.outputs[0], old, top.outputs[0])):
        link(s, mix.inputs[i])
    link(mix.outputs[0], out.inputs["Surface"])
