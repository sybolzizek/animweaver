"""Metric grain for bound garments. No image projection or object-space sliding."""

import numpy as np

from . import surface_fields as sf
from .shot_clock import set_source_time


def _read(items, prop, width=3, dtype="f"):
    out = np.empty((len(items), width), dtype)
    items.foreach_get(prop, out.ravel())
    return out


def _rest(ob):
    me = ob.data
    keys = me.shape_keys
    data = keys.reference_key.data if keys else me.vertices
    return _read(data, "co").astype(float)


def _tri(me):
    me.calc_loop_triangles()
    return _read(me.loop_triangles, "vertices", 3, "i")


def _smooth(values, edges, passes):
    a, b = edges.T
    count = np.maximum(1, np.bincount(edges.ravel(), minlength=len(values)))
    for _ in range(passes):
        v = np.bincount(a, values[b], minlength=len(values))
        v += np.bincount(b, values[a], minlength=len(values))
        values = 0.5 * (values + v / count)
    return values


def garment_fields(obj, trim=(), *, metres=1.0):
    """Freeze metric coordinates, signed wear and distance to actual piping.

    Bind once before animating. Garment and trim must share a world rest pose.
    Input meshes need consistent winding. Distances are measured in metres.
    """
    if metres <= 0 or not np.isfinite(metres):
        raise ValueError("metres per unit must be positive")
    me = obj.data
    transform = np.asarray(obj.matrix_world.to_3x3()) * metres
    xyz = _rest(obj) @ transform.T
    faces = _tri(me)
    if np.linalg.det(transform) < 0:
        faces = faces[:, ::-1]
    edges = _read(me.edges, "vertices", 2, "i")
    curv = sf.measure(xyz, faces)["curvature"]
    wear = _smooth(np.clip(curv / 53, -1, 1), edges, 3)
    distance = np.full(len(xyz), 0.05)
    for piece in trim:
        mat = np.asarray(obj.matrix_world.inverted() @ piece.matrix_world)
        q = (_rest(piece) @ mat[:3, :3].T + mat[:3, 3]) @ transform.T
        tree = sf.surface_tree(q, _tri(piece.data))
        for i, pt in enumerate(xyz):
            d = tree.find_nearest(pt, distance[i])[3]
            if d is not None:
                distance[i] = d
    return dict(rest=xyz, wear=wear, seam=sf.field_range(distance, 0.015, 0.001))


def leather(
    obj,
    slot,
    *,
    trim=(),
    color=(0.049, 0.018, 0.010),
    pitch=0.00175,
    roughness=0.405,
    metres=1.0,
):
    """Replace one opaque leather slot, retaining other slots, UVs and the source material.

    Colour is scene-linear. Pitch is the mean grain spacing in metres. Opt in
    to a clean BSDF so old normal chains and baked lighting cannot leak through.
    """
    import bpy

    if not 0 <= slot < len(obj.material_slots) or obj.data.users != 1:
        raise ValueError("expected a single-user garment and valid slot")
    if not 0.0002 <= pitch <= 0.01 or not 0.25 <= roughness <= 0.75:
        raise ValueError("invalid pitch or roughness")
    if np.shape(color) != (3,) or not np.all(np.isfinite(color)) or min(color) < 0:
        raise ValueError("expected an RGB reflectance")
    fields = garment_fields(obj, trim, metres=metres)
    sf.publish(obj, fields, prefix="aw_grain_")
    mat = bpy.data.materials.new("Milled leather")
    mat.use_nodes = True
    t = mat.node_tree
    bs = t.nodes["Principled BSDF"]
    bs.location = (1140, 300)
    out = t.nodes["Material Output"]
    out.location = (1490, 300)

    def wire(socket, value):
        if hasattr(value, "is_output"):
            t.links.new(value, socket)
        else:
            socket.default_value = value

    def node(kind, x, y, label, **inputs):
        n = t.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        n.label = label
        for name, value in inputs.items():
            wire(n.inputs[name], value)
        return n

    def attr(name, y):
        n = node("Attribute", -1820, y, name)
        n.attribute_name = "aw_grain_" + name
        return n.outputs["Vector" if fields[name].ndim == 2 else "Fac"]

    def mad(x, y, label, signal, gain, bias, clamp=False):
        n = node("Math", x, y, label)
        n.operation = "MULTIPLY_ADD"
        n.use_clamp = clamp
        for i, v in enumerate((signal, gain, bias)):
            wire(n.inputs[i], v)
        return n.outputs[0]

    xyz = attr("rest", 130)
    wear = attr("wear", 750)
    seam = attr("seam", 480)
    dye = node(
        "TexNoise",
        -1540,
        960,
        "Dye uptake",
        Vector=xyz,
        Scale=14.0,
        Detail=4.0,
        Roughness=0.62,
        Distortion=0.3,
    ).outputs["Fac"]
    crease = node(
        "TexNoise",
        -1540,
        520,
        "Rolled grain",
        Vector=xyz,
        Scale=104.0,
        Detail=3.0,
        Roughness=0.55,
        Distortion=0.42,
    )
    pores = node(
        "TexNoise",
        -1540,
        40,
        "Pores",
        Vector=xyz,
        Scale=1.65 / pitch,
        Detail=2.0,
        Roughness=0.55,
    ).outputs["Fac"]
    warp = node(
        "TexNoise",
        -1540,
        -420,
        "Irregular cells",
        Vector=xyz,
        Scale=0.61 / pitch,
        Detail=2.4,
        Roughness=0.52,
    )
    shift = node("VectorMath", -1310, -440, "Grain warp")
    shift.operation = "SCALE"
    wire(shift.inputs[0], warp.outputs["Color"])
    wire(shift.inputs["Scale"], pitch * 1.55)
    stretch = node("VectorMath", -1090, -440, "Rest grain")
    stretch.operation = "ADD"
    wire(stretch.inputs[0], xyz)
    wire(stretch.inputs[1], shift.outputs[0])
    cell = node("TexVoronoi", -870, -400, "Grain boundary")
    cell.feature = "DISTANCE_TO_EDGE"
    wire(cell.inputs["Vector"], stretch.outputs[0])
    wire(cell.inputs["Scale"], 1 / pitch)
    edge = mad(-640, -400, "Pebble", cell.outputs["Distance"], 5.5, 0, True)
    low = mad(-1250, 870, "Dye depth", dye, 0.9, 0.012)
    low = mad(-1020, 870, "Surface mottling", crease.outputs[0], 0.42, low)
    low = mad(-800, 870, "Burnished folds", wear, 0.30, low)
    low = mad(-570, 870, "Worn seams", seam, 0.20, low)
    low = mad(-340, 870, "Grain variation", warp.outputs[0], 0.44, low)
    tone = mad(-110, 870, "Fibre edges", edge, 0.135, low)
    base = node("MixRGB", 360, 860, "Aniline dye")
    base.blend_type = "MULTIPLY"
    wire(base.inputs[0], 1.0)
    wire(base.inputs[1], (*color, 1.0))
    wire(base.inputs[2], tone)
    wire(bs.inputs["Base Color"], base.outputs[0])
    gloss = mad(-970, 430, "Natural oil", dye, -0.21, roughness + 0.105)
    gloss = mad(-710, 430, "Polished ridges", wear, -0.065, gloss)
    gloss = mad(-450, 430, "Edge polish", seam, -0.052, gloss)
    gloss = mad(-180, 430, "Breakup", crease.outputs[0], 0.20, gloss)
    gloss = mad(60, 430, "Grain depth", edge, -0.105, gloss)
    wire(
        bs.inputs["Roughness"],
        mad(
            330,
            420,
            "Pore scatter",
            pores,
            0.1,
            mad(80, 140, "Bias", gloss, 1, -0.08),
            True,
        ),
    )
    grain = mad(
        -380,
        -410,
        "Grain plate",
        edge,
        0.40,
        mad(-740, 80, "Soft pores", pores, 0.60, 0),
    )
    bump = node(
        "Bump",
        70,
        -190,
        "Soft creases",
        Strength=0.62,
        Distance=0.00085 / metres,
        Height=crease.outputs[0],
    )
    tooth = node(
        "Bump",
        390,
        -190,
        "Pebble relief",
        Strength=0.61,
        Distance=pitch * 0.145 / metres,
        Height=grain,
        Normal=bump.outputs[0],
    )
    wire(bs.inputs["Normal"], tooth.outputs[0])
    wire(bs.inputs["Specular IOR Level"], 0.39)
    wire(bs.inputs["Coat Weight"], 0.125)
    wire(bs.inputs["Coat Roughness"], 0.31)
    wire(bs.inputs["Coat Normal"], tooth.outputs[0])
    wire(bs.inputs["Sheen Weight"], 0.045)
    obj.material_slots[slot].material = mat
    return mat


def recover_folds(
    rest,
    posed,
    edges,
    triangles,
    *,
    paired=False,
    pinned=0.0,
    limit=0.005,
    strength=0.85,
    max_stretch=1.18,
):
    """Redistribute excessive stretch and sharpen existing folds under load.

    All distances are in metres. For a doubled shell, store the outer skin
    first and the matching lining second. Both follow the outer correction.
    This operation preserves the supplied pose at seams and does not retime it.
    """
    from .surface_relief import displace

    r, p = (np.asarray(x, float) for x in (rest, posed))
    e, t = map(np.asarray, (edges, triangles))
    if (
        p.shape != r.shape
        or p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or (paired and len(r) % 2)
        or not np.isfinite([limit, strength, max_stretch]).all()
        or limit < 0
        or strength < 0
        or max_stretch < 1
    ):
        raise ValueError("invalid garment coordinates or recovery limits")
    for a, width in ((e, 2), (t, 3)):
        if (
            a.ndim != 2
            or a.shape[1] != width
            or not len(a)
            or a.dtype.kind not in "iu"
            or a.min() < 0
            or a.max() >= len(p)
        ):
            raise ValueError("invalid mesh indices")
    n = len(p) // 2 if paired else len(p)
    weights = np.broadcast_to(np.asarray(pinned, float), (len(p),))
    if not np.isfinite(weights).all() or weights.min() < 0 or weights.max() > 1:
        raise ValueError("pin weights must be in [0,1]")
    free = 1 - weights.reshape(-1, n).max(axis=0)
    surface = t[(t < n).all(1)]
    graph = e[(e < n).all(1)]
    if not len(graph):
        raise ValueError("missing outer edges")
    a, b = graph.T

    def length(x):
        return np.linalg.norm(x, axis=1)

    def diffuse(x, it):
        return np.column_stack([_smooth(v, graph, it) for v in x.T])

    def gather(x):
        return np.column_stack(
            [
                np.bincount(a, v, minlength=n) - np.bincount(b, v, minlength=n)
                for v in x.T
            ]
        )

    target = length(r[a] - r[b])
    if np.any(target < 1e-9):
        raise ValueError("collapsed rest edge")
    degree = np.maximum(1, np.bincount(graph.ravel(), minlength=n))
    x = p[:n]
    q = x.copy()
    # Jacobi projection on stretched edges only. Contracted folds retain slack.
    for _ in range(8):
        d = q[b] - q[a]
        error = np.maximum(0, 1 - max_stretch * target / np.maximum(1e-10, length(d)))
        q += gather(d * error[:, None]) * (0.68 * free / degree)[:, None]
    normal = sf.measure(q, surface)["normal"]
    compression = np.clip(1 - length(x[b] - x[a]) / target, 0, 0.45)
    load = np.bincount(graph.ravel(), np.repeat(compression, 2), minlength=n) / degree
    load = sf.field_range(_smooth(load, graph, 6), 0.012, 0.12)
    # Two diffusion scales isolate local ridges from the volume of the limb.
    fine = diffuse(q, 2)
    band = ((fine - diffuse(fine, 22)) * normal).sum(1)
    depth = load * strength * np.clip(band - 0.0006, -0.004, 0.0025)
    delta = (q - x + normal * depth[:, None]) * free[:, None]
    magnitude = np.minimum(limit, length(delta))
    delta[length(delta) == 0] = [0, 0, 1]
    direction = np.tile(delta, (len(p) // n, 1))
    for _ in range(12):
        updated, report = displace(
            p,
            t,
            direction=direction,
            gain=np.tile(magnitude, len(p) // n),
            min_ratio=0.35,
        )
        if not paired or not np.any(report["limited"]):
            return updated
        # If one side hits its area bound, shorten the paired side as well.
        magnitude = report["offset"].reshape(2, n).min(axis=0)
    raise ValueError("could not retain paired shell offsets")


def evaluate_folds(scene, obj, frames, *, slot=0, paired=False, **options):
    """Sample a bound, topology-preserving garment before any render overrides.

    Returns local coordinates keyed by source time, including subframes. The object and the source pose
    remain live. Use on meshes with metre scene units and a fixed object scale.
    """
    import bpy
    from .blender_motion import _restore_frame

    me = obj.data
    rest = _rest(obj)
    faces = _tri(me)
    edges = _read(me.edges, "vertices", 2, "i")
    material = _read(me.loop_triangles, "material_index", 1, "i").ravel()
    if slot not in material:
        raise ValueError("missing garment slot")
    seam = me.attributes.get("aw_grain_seam")
    guard = _read(seam.data, "value", 1).ravel() if seam else np.zeros(len(rest))
    guard[faces[material != slot].ravel()] = 1
    samples = {}
    with _restore_frame(scene):
        for frame in frames:
            set_source_time(scene, frame)
            bpy.context.view_layer.update()
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if len(evaluated.data.vertices) != len(rest) or not np.array_equal(
                edges, _read(evaluated.data.edges, "vertices", 2, "i")
            ):
                raise ValueError("garment topology changed during deformation")
            transform = np.asarray(evaluated.matrix_world.to_3x3()).T
            coordinates = _read(evaluated.data.vertices, "co")
            out = recover_folds(
                rest @ transform,
                coordinates @ transform,
                edges,
                faces,
                paired=paired,
                pinned=guard,
                **options,
            )
            samples[frame] = (out @ np.linalg.inv(transform)).astype("f")
    return samples


def _fold_peak(key, begin, time, end):
    if begin == time - 1 and end == time + 1:
        for t, value in ((begin, 0), (time, 1), (end, 0)):
            key.value = value
            key.keyframe_insert("value", frame=t)
        return

    # Seed the correct action slot. Repeated keyframe_insert or FCurve.update
    # merges keys less than .01 frames apart, leaving whole poses switched on.
    key.keyframe_insert("value", frame=time)
    keys = key.id_data
    action = keys.animation_data.action
    path = key.path_from_id("value")
    if hasattr(action, "fcurve_ensure_for_datablock"):
        curve = action.fcurve_ensure_for_datablock(keys, path)
    else:
        curve = action.fcurves.find(path)
    points = curve.keyframe_points
    points.add(2)
    points.foreach_set("co", (begin, 0, time, 1, end, 0))
    for point in points:
        point.interpolation = "LINEAR"
    if hasattr(points, "handles_recalc"):
        points.handles_recalc()


def pose_copy(scene, obj, samples, *, keep_tail=0, interpolate=False):
    """Create a render copy from local samples. The source rig remains intact.

    Set the original's render visibility separately after any scene isolation.
    Only the explicitly sampled times are guaranteed. Neighboring keys
    within a frame must not contribute at the next exposure.
    Preserve keep_tail render modifiers omitted from the solve. Set
    interpolate to span consecutive samples even across sparse frame gaps.
    """
    if not isinstance(keep_tail, int) or not 0 <= keep_tail <= len(obj.modifiers):
        raise ValueError("Invalid render modifier count")
    if not samples or any(
        not isinstance(k, (int, float)) or not np.isfinite(k)
        or np.shape(v) != (len(obj.data.vertices), 3)
        or not np.isfinite(v).all()
        for k, v in samples.items()
    ):
        raise ValueError(
            "expected finite coordinates per mesh vertex and source time"
        )
    times = sorted(samples)
    # Blender evaluates F-Curves at single precision with a 1e-4 frame tolerance.
    if np.any(np.diff(np.asarray(times, dtype="f")) <= 1e-4):
        raise ValueError("Source times too close for Blender to resolve distinct poses")
    copy = obj.copy()
    copy.data = obj.data.copy()
    scene.collection.objects.link(copy)
    if keep_tail:
        for mod in list(copy.modifiers)[:-keep_tail]:
            copy.modifiers.remove(mod)
    else:
        copy.modifiers.clear()
    copy.shape_key_clear()
    first = times[0]
    copy.data.vertices.foreach_set("co", np.asarray(samples[first], "f").ravel())
    copy.data.update()
    copy.shape_key_add(name="Basis", from_mix=False)
    for i, f in enumerate(times[1:], 1):
        k = copy.shape_key_add(name=f"Fold {f}", from_mix=False)
        k.data.foreach_set("co", np.asarray(samples[f], "f").ravel())
        begin = times[i - 1] if interpolate else max(f - 1, times[i - 1])
        end = times[i + 1] if i + 1 < len(times) else f + 1
        if not interpolate:
            end = min(f + 1, end)
        _fold_peak(k, begin, f, end)
    return copy
