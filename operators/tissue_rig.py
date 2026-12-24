"""Bake Rigify DEF motion to and from the numerical tissue solver. Blender only at call time."""

import numpy as np

BINDINGS = {
    "spine01": "spine.003",
    "spine02": "spine.002",
    "spine04": "spine.001",
    "neck02": "spine.005",
    "head": "spine.006",
    "root": "spine",
    **{
        k + "." + s: v + "." + s
        for s in "LR"
        for k, v in (
            ("shoulder01", "shoulder"),
            ("upperarm01", "upper_arm"),
            ("lowerarm01", "forearm"),
        )
    },
}


def install(obj, path):
    """Apply both stages on a fresh actor. Keep the key layer if tension is rejected."""
    count = attach(obj, path)
    mod = attach_tension(obj, path)
    try:
        records = guard_tension(obj, mod, path)
    except Exception:
        if mod is not None:
            mod.show_render = mod.show_viewport = False
        raise
    return dict(keys=count, unsafe_vertices=records)


def sample(obj, rig, path, *, frames=None, bindings=BINDINGS):
    """Capture the actual skinned cage before subdivision. First frame is neutral."""
    import bpy
    from .blender_motion import _frames, _restore_frame

    scene = bpy.context.scene
    frames = _frames(
        range(scene.frame_start, scene.frame_end + 1) if frames is None else frames
    )
    if not np.allclose(obj.matrix_world, rig.matrix_world):
        raise ValueError("Expected shared rig space")
    bones = [rig.pose.bones["DEF-" + v] for v in bindings.values()]
    data = obj.data
    data.calc_loop_triangles()
    tri = np.array([p.vertices[:] for p in data.loop_triangles])
    edges = np.array([e.vertices[:] for e in data.edges])
    pos = np.empty((len(frames), len(data.vertices), 3), "f")
    matrices = []
    high = [
        m for m in obj.modifiers if m.show_viewport and m.type in ("SUBSURF", "NODES")
    ]
    with _restore_frame(scene):
        try:
            for m in high:
                m.show_viewport = False
            for i, f in enumerate(frames):
                scene.frame_set(f)
                ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                if len(ev.data.vertices) != pos.shape[1]:
                    raise ValueError("Need a fixed topology skin")
                ev.data.vertices.foreach_get("co", pos[i].ravel())
                matrices.append([np.array(p.matrix) for p in bones])
        finally:
            for m in high:
                m.show_viewport = True
    mat = np.asarray(matrices)
    np.savez(
        path,
        frames=frames,
        edges=edges,
        tri=tri,
        skin=pos,
        names=list(bindings),
        transforms=mat @ np.linalg.inv(mat[0]),
        fps=scene.render.fps / scene.render.fps_base,
    )


def attach(obj, path):
    """Install reversible bind-space keys, leaving all existing character keys intact."""
    import bpy
    from .blender_motion import _linear
    from .body_sections import transfer_frames

    data = obj.data
    with np.load(path) as a:
        frames, delta, tracks, neutral = (
            a[k] for k in ("frames", "delta", "tracks", "neutral")
        )
        edges = np.array([e.vertices[:] for e in data.edges])
        if not np.array_equal(edges, a["edges"]) or len(neutral) != len(data.vertices):
            raise ValueError("Skin topology changed")
        if (
            delta.shape != (len(tracks), len(neutral), 3)
            or tracks.shape != (len(delta), len(frames))
            or not len(delta)
            or not np.isfinite(delta).all()
            or not np.isfinite(tracks).all()
        ):
            raise ValueError("Invalid tissue modes")
    if bpy.context.scene.frame_current != frames[0]:
        raise ValueError("Attach at the sampled neutral frame")
    if not data.shape_keys or data.shape_keys.animation_data:
        raise ValueError("Requires static relative shape keys on input")
    keys = data.shape_keys.key_blocks
    base = np.array([v.co[:] for v in keys[0].data])
    bind = base.copy()
    for key in list(keys)[1:]:
        if key.mute or not key.value:
            continue
        if key.vertex_group:
            raise ValueError("Masked input shape keys unsupported")
        bind += key.value * (
            np.array([v.co[:] for v in key.data])
            - np.array([v.co[:] for v in key.relative_key.data])
        )
    axes = transfer_frames(neutral, bind, edges)
    for i, (field, track) in enumerate(zip(delta, tracks)):
        key = obj.shape_key_add(name=f"Tissue {i:02d}", from_mix=False)
        key.slider_min = -1
        co = base + np.einsum("vij,vj->vi", axes, field)
        key.data.foreach_set("co", np.ascontiguousarray(co, "f").ravel())
        for f, x in zip(frames, track):
            key.value = float(x)
            key.keyframe_insert(data_path="value", frame=int(f))
    _linear(data.shape_keys.animation_data.action)
    data.update()
    bpy.context.scene.frame_set(int(frames[0]))
    return len(delta)


def attach_tension(obj, path, *, iterations=46):
    """Relax only the normal component of creases under tensile strain, after skin relief."""
    import bpy
    from .blender_motion import _linear

    with np.load(path) as a:
        fields, drive, frames = a["tension"], a["drive"], a["frames"]
        if not np.array_equal([e.vertices[:] for e in obj.data.edges], a["edges"]):
            raise ValueError("Tension topology changed")
    if not len(fields):
        return None
    if (
        fields.shape != (len(drive), len(obj.data.vertices))
        or drive.shape != (len(fields), len(frames))
        or not np.isfinite(fields).all()
        or not np.isfinite(drive).all()
        or not isinstance(iterations, int)
        or iterations < 1
    ):
        raise ValueError("Invalid tension modes")
    names = [f"aw_strain_{i}" for i in range(len(fields))]
    if any(name in obj.data.attributes for name in names):
        raise ValueError("Tension already attached")
    tree = bpy.data.node_groups.new("Tissue tension", "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )

    def node(name, x, y):
        v = tree.nodes.new(name)
        v.location = (x, y)
        return v

    link = tree.links.new
    total = None
    for i, (name, field, track) in enumerate(zip(names, fields, drive)):
        attr = obj.data.attributes.new(name, "FLOAT", "POINT")
        attr.data.foreach_set("value", np.ascontiguousarray(field, "f"))
        read = node("GeometryNodeInputNamedAttribute", -760, -330 * i)
        read.data_type = "FLOAT"
        read.inputs["Name"].default_value = name
        scale = node("ShaderNodeMath", -480, -330 * i)
        scale.operation = "MULTIPLY_ADD"
        link(read.outputs["Attribute"], scale.inputs[0])
        if total is not None:
            link(total, scale.inputs[2])
        else:
            scale.inputs[2].default_value = 0.0
        for f, x in zip(frames, track):
            scale.inputs[1].default_value = float(x)
            scale.inputs[1].keyframe_insert(data_path="default_value", frame=int(f))
        total = scale.outputs[0]
    scale.use_clamp = True
    _linear(tree.animation_data.action)
    pos = node("GeometryNodeInputPosition", -300, 450)
    blur = node("GeometryNodeBlurAttribute", -80, 450)
    blur.data_type = "FLOAT_VECTOR"
    blur.inputs["Iterations"].default_value = iterations
    link(pos.outputs[0], blur.inputs["Value"])
    delta = node("ShaderNodeVectorMath", 140, 450)
    delta.operation = "SUBTRACT"
    link(blur.outputs["Value"], delta.inputs[0])
    link(pos.outputs[0], delta.inputs[1])
    proj = node("ShaderNodeVectorMath", 350, 450)
    proj.operation = "PROJECT"
    link(delta.outputs[0], proj.inputs[0])
    link(node("GeometryNodeInputNormal", 100, 180).outputs[0], proj.inputs[1])
    strength = node("ShaderNodeVectorMath", 570, 450)
    strength.operation = "SCALE"
    link(proj.outputs[0], strength.inputs[0])
    link(total, strength.inputs["Scale"])
    move = node("GeometryNodeSetPosition", 790, 660)
    link(node("NodeGroupInput", 500, 710).outputs[0], move.inputs[0])
    link(strength.outputs[0], move.inputs["Offset"])
    link(move.outputs[0], node("NodeGroupOutput", 1020, 660).inputs[0])
    mod = obj.modifiers.new("Tissue tension", "NODES")
    mod.node_group = tree
    obj.data.update()
    bpy.context.scene.frame_set(int(frames[0]))
    return mod


def unsafe_faces(reference, posed, tri, *, min_area=0.42, max_area=2.3):
    """Test signed projected area on identical triangles, ignoring pre-existing degeneracy."""

    def cross(x):
        a, b, c = x[tri].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    if reference.shape != posed.shape or not np.isfinite(posed).all():
        raise ValueError("Invalid evaluated skin")
    old, new = cross(reference), cross(posed)
    area = np.sum(old * old, 1)
    return (area > 1e-24) & (
        (np.sum(old * new, 1) < min_area * area)
        | (np.sum(new * new, 1) > max_area**2 * area)
    )


def guard_tension(obj, mod, path, *, passes=3):
    """Attenuate folding material patches over the entire clip with one continuous mask.
    Compare the last modifier to its immediate input. Map affected vertices to the
    neutral cage, independent of the current pose and any incidental self-contact.
    """
    import bpy
    from mathutils.kdtree import KDTree
    from .blender_motion import _restore_frame

    with np.load(path) as a:
        frames, neutral, fields = a["frames"], a["neutral"], a["tension"]
    if mod is None:
        return []
    if obj.modifiers[-1] != mod or not mod.show_viewport:
        raise ValueError("Tension must be the last enabled modifier")
    scene = bpy.context.scene

    def evaluate(active):
        mod.show_viewport = active
        bpy.context.view_layer.update()
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        xyz = np.empty((len(mesh.vertices), 3), "f")
        mesh.vertices.foreach_get("co", xyz.ravel())
        return xyz, mesh

    records = []
    mask = np.ones(len(neutral))
    with _restore_frame(scene):
        scene.frame_set(int(frames[0]))
        rest, mesh = evaluate(True)
        mesh.calc_loop_triangles()
        tri = np.array([t.vertices[:] for t in mesh.loop_triangles])
        for step in range(passes + 1):
            bad = set()
            for f in frames:
                scene.frame_set(int(f))
                p, _ = evaluate(False)
                q, _ = evaluate(True)
                failed = unsafe_faces(p, q, tri)
                if failed.any():
                    bad.update(tri[failed].ravel())
            records.append(len(bad))
            if not bad:
                return records
            if step == passes:
                break
            tree = KDTree(len(bad))
            for ix in bad:
                tree.insert(rest[ix], int(ix))
            tree.balance()
            dist = np.array([tree.find(v)[2] for v in neutral])
            # Fade the affected patch over several neutral edges, once for all poses.
            edges = np.array([e.vertices[:] for e in obj.data.edges])
            span = np.linalg.norm(neutral[edges[:, 0]] - neutral[edges[:, 1]], axis=1)
            radius = np.median(span[dist[edges].min(1) < 0.04])
            if not np.isfinite(radius) or radius <= 0:
                break
            t = np.clip((dist / radius - 1 - step) / 3, 0, 1)
            mask *= t * t * (3 - 2 * t)
            for i, field in enumerate(fields):
                attr = obj.data.attributes[f"aw_strain_{i}"]
                attr.data.foreach_set("value", np.ascontiguousarray(field * mask, "f"))
            obj.data.update()
    mod.show_render = mod.show_viewport = False
    raise ValueError(f"Unsafe surface tension layer disabled: {records}")


# Separate palette keeps upper-only carriers backward compatible.
LEG_BINDINGS = {
    k + "." + s: v + "." + s
    for s in "LR"
    for k, v in (("upperleg01", "thigh"), ("lowerleg01", "shin"), ("foot", "foot"))
}
