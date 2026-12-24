"""Contact-local compressive shape keys for posed skinned Mesh objects (Blender).
The displacements are solved in metres on the evaluated carrier, then inverted
through the armature to travel with the skin and all nearby bound material.
"""

from contextlib import contextmanager
import numpy as np
from .freeform import unit
from .soft_motion import lag, smooth


def response(fps, hold=1):
    """Attack on contact, brief lock, then damped rebound. No pre-contact drift."""
    n = max(4, round(0.25 * fps))
    force = np.r_[np.ones(1), np.zeros(n)]
    spring = lag(force, fps=fps, frequency=6.25, damping=0.34, steps=10)
    return np.r_[0.0, np.ones(max(0, hold - 1)), spring[:-1], 0.0]


def displacement(points, center, normal, radius, depth):
    """Volume-compensating difference of Gaussian lobes in the contact plane."""
    d = points - center
    z = d @ normal
    radial = np.maximum((d * d).sum(1) - z * z, 0) / (2 * radius * radius)
    ratio = 0.32
    surface = (ratio * np.exp(-ratio * radial) - np.exp(-radial)) / (1 - ratio)
    surface *= 1 - smooth(0.50, 1.68, np.abs(z) / radius)
    surface *= 1 - smooth(6, 10, radial)
    return normal * (surface * depth)[:, None]


def _world(obj, graph):
    ev = obj.evaluated_get(graph)
    data = ev.data
    if len(data.vertices) != len(obj.data.vertices):
        raise ValueError("Evaluated carrier topology changed at " + obj.name)
    p = np.empty(3 * len(data.vertices), "f")
    data.vertices.foreach_get("co", p)
    M = np.asarray(ev.matrix_world)
    return p.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def _surface(obj, points, anchor, approach, side):
    # Restrict a limb hit to its side. A crossed forearm must not attract
    # the query for the sternum underneath it.
    from mathutils.bvhtree import BVHTree

    token = side.split(".")[0]
    select = {
        "chin": ("head", "neck"),
        "temple": ("head",),
        "neck": ("head", "neck", "spine01"),
        "chest": ("spine",),
        "back": ("spine",),
        "ribs": ("spine",),
        "core": ("spine",),
        "knee": ("lowerleg", "upperleg"),
        "foot": ("lowerleg", "foot"),
    }.get(token, ())
    vg = {
        g.index
        for g in obj.vertex_groups
        if g.name.startswith(select) and ("." not in side or g.name.endswith(side[-2:]))
    }
    keep = np.sum((points - anchor) ** 2, axis=1) < 0.22**2
    if vg:
        for i in np.flatnonzero(keep):
            keep[i] = any(
                w.group in vg and w.weight > 0.13 for w in obj.data.vertices[i].groups
            )
    polygons = [tuple(f.vertices) for f in obj.data.polygons if keep[f.vertices[0]]]
    if not polygons:
        return None
    tree = BVHTree.FromPolygons(points, polygons)
    sidestep = anchor + (0.025 if token in ("neck", "chin") else 0.055) * approach
    rows = tree.find_nearest_range(sidestep, 0.18)
    if not rows:
        return None

    def rank(hit):
        p, n, _, dist = hit
        return dist + 0.07 * (1.0 - n.dot(approach))

    hit = min(rows, key=rank)
    p, n = np.array(hit[0]), np.array(hit[1])
    if n @ approach < 0.05 or np.linalg.norm(p - anchor) > 0.145:
        return None
    return p, unit(0.70 * n + 0.30 * approach)


@contextmanager
def _cage(objects):
    import bpy

    disabled = []
    try:
        for obj in objects:
            for m in obj.modifiers:
                if m.type != "ARMATURE" and m.show_viewport:
                    disabled.append(m)
                    m.show_viewport = False
        bpy.context.view_layer.update()
        yield
    finally:
        for m in disabled:
            m.show_viewport = True
        bpy.context.view_layer.update()


def _layer(obj, points, center, normal, radius, depth, graph, scene):
    field = displacement(points, center, normal, radius, depth)
    return skin_offset(obj, field, graph, scene)


def skin_offset(obj, field, graph, scene):
    """Transfer a world space displacement back to the unposed mesh cage."""
    active = np.flatnonzero(np.linalg.norm(field, axis=1) > 0.000035)
    if not len(active):
        return
    local = field[active] @ np.linalg.inv(np.asarray(obj.matrix_world)[:3, :3]).T
    obj.crazyspace_eval(graph, scene)
    try:
        inverse = np.array(
            [
                tuple(
                    obj.crazyspace_displacement_to_original(
                        vertex_index=int(i), displacement=d
                    )
                )
                for i, d in zip(active, local)
            ]
        )
    finally:
        obj.crazyspace_eval_clear()
    if not np.all(np.isfinite(inverse)):
        raise ValueError("Invalid inverse skin displacement")
    return obj, active, inverse


def _key(obj, indices, delta, track, name, frame):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    base = obj.data.shape_keys.reference_key
    k = obj.shape_key_add(name=name, from_mix=False)
    k.slider_min = -1.0
    pos = np.empty(len(base.data) * 3, "f")
    base.data.foreach_get("co", pos)
    pos.reshape(-1, 3)[indices] += delta
    k.data.foreach_set("co", pos)
    for offset, gain in enumerate(track):
        k.value = float(gain)
        k.keyframe_insert(data_path="value", frame=frame - 1 + offset)
    k.value = 0.0
    obj.data.update()


def _surfaces(scene, prefix):
    rig = scene.objects[scene["aw_actor" if prefix == "A" else "aw_rival"]]

    def valid(ob):
        return (
            ob.type == "MESH"
            and ob.data.users == 1
            # Hidden support meshes feed the native render shell through
            # geometry nodes and still have to carry the surface warp.
            and (ob.data.shape_keys is None or ob.data.shape_keys.use_relative)
            and any(m.type == "ARMATURE" and m.object == rig for m in ob.modifiers)
            and not any(m.type == "MASK" for m in ob.modifiers)
        )

    objects = sorted(
        (ob for ob in scene.objects if valid(ob)),
        key=lambda o: len(o.vertex_groups),
        reverse=True,
    )
    if not objects:
        raise ValueError("No skinned carrier for " + prefix)
    return objects


def install(scene, tracks, hits):
    """Install additive contact shapes on a newly assembled cast, no pose edits.

    tracks['time'] maps consecutive Blender frames to source time. Each hit
    supplies frame (source index), target and striker (point keys), strength,
    and optionally hold_frames in output samples. Returned contact positions
    are in world space before compression for camera projection. A row with
    'skip' has no valid contact position. depth_mm is requested displacement,
    prior to subdivision. The regression samples the actual smoothed result.

    Scene properties aw_actor and aw_rival designate the two armatures. Use
    single-user mesh data with relative shape keys. Install once per fresh
    take before switching shot visibility or sampling cloth and hair caches.
    """
    import bpy

    hits = list(hits)
    if not hits:
        return []
    previous = scene.frame_current
    times = np.asarray(tracks["time"])
    if (
        times.ndim != 1
        or not len(times)
        or not np.all(np.isfinite(times))
        or np.any(np.diff(times) < 0)
    ):
        raise ValueError("Expected a monotone sample clock")
    roles = {h["target"].split(":")[0] for h in hits}
    objects = {r: _surfaces(scene, r) for r in roles}
    layers = []
    result = []
    try:
        with _cage([o for cast in objects.values() for o in cast]):
            for hit in hits:
                f = int(hit["frame"])
                target = hit["target"]
                striker = hit["striker"]
                power = float(hit.get("strength", 1))
                if not np.isfinite(power) or power < 0:
                    raise ValueError("Contact strength must be finite and nonnegative")
                if power == 0:
                    continue
                who, point = target.split(":")
                src, part = striker.split(":")
                rows = objects[who]
                i = int(np.argmin(abs(times - f)))
                k = scene.frame_start + i
                scene.frame_set(k)
                graph = bpy.context.evaluated_depsgraph_get()
                contact = np.asarray(tracks[striker][i], float)
                anchor = np.asarray(tracks[target][i], float)
                sweep = point.startswith(("knee.", "foot.")) and part.startswith(
                    "foot."
                )
                if sweep:
                    ankle = tracks[who + ":foot" + point[-2:]][i]
                    seg = tracks[who + ":knee" + point[-2:]][i] - ankle
                    anchor = ankle + seg * np.clip(
                        (contact - ankle) @ seg / (seg @ seg), 0.1, 1.0
                    )
                shoulder = part.startswith("shoulder.")
                grip = point in ("neck", "chin") and part.startswith("hand.")
                reference = np.asarray(tracks[src + ":chest"][i]) - anchor
                if np.linalg.norm(reference) < 1e-6:
                    reference = np.asarray(tracks[src + ":core"][i]) - anchor
                direction = unit(reference)
                if point == "back" and part.startswith("hand."):
                    # An off-axis punch must sample the travelling back,
                    # rather than follow the attacker's turned sternum.
                    direction = unit(anchor - tracks[who + ":core"][i])
                if sweep and np.linalg.norm(contact - anchor) > 1e-6:
                    # During a floor sweep the torso may already have
                    # passed the shin. Approach radially from the ankle.
                    direction = unit(contact - anchor)
                if shoulder:
                    # The deltoid marker is at the humeral head, behind
                    # the sleeve. Aim between the clavicle and arm centres.
                    toward = contact - anchor + 0.12 * direction
                    if np.linalg.norm(toward) > 1e-6:
                        direction = unit(toward)
                if grip and who + ":matrix" in tracks:
                    right = np.asarray(tracks[who + ":matrix"][i])[:, 0]
                    sign = np.clip((contact - anchor) @ right / 0.055, -1.0, 1.0)
                    direction = unit(
                        direction + (1.6 if point == "neck" else 0.48) * sign * right
                    )
                anchor = anchor + (0.25 if shoulder else 0.64 if grip else 0.56) * (
                    contact - anchor
                )
                positions = _world(rows[0], graph)
                surface = _surface(rows[0], positions, anchor, direction, point)
                info = dict(
                    frame=f, target=target, striker=striker, depth_mm=0.0, layers=[]
                )
                result.append(info)
                if surface is None:
                    info["skip"] = "no facing surface"
                    continue
                center, normal = surface
                gap = np.linalg.norm(contact - center)
                reach = (
                    0.18 if shoulder else 0.16 if part.startswith("foot.") else 0.122
                )
                if gap > reach:
                    info["skip"] = "out of reach"
                    continue
                bony = point.startswith(("chin", "neck", "temple", "knee", "foot"))
                radius = (0.033 if bony else 0.073 if shoulder else 0.055) * np.clip(
                    power**0.25, 0.84, 1.2
                )
                depth = (0.008 if bony else 0.017) * np.clip(power, 0.2, 1.44)
                depth *= 1 - smooth(reach * 0.73, reach, gap)
                track = response(
                    scene.render.fps / scene.render.fps_base,
                    int(hit.get("hold_frames", 1)),
                )
                info.update(
                    world=center.tolist(),
                    normal=normal.tolist(),
                    gap_mm=round(1000 * gap, 2),
                    depth_mm=round(depth * 1000, 2),
                )
                for index, ob in enumerate(rows):
                    p = positions if not index else _world(ob, graph)
                    if not len(p):
                        continue
                    layer = _layer(ob, p, center, normal, radius, depth, graph, scene)
                    if layer is not None:
                        layers.append(
                            (*layer, track, "Impact " + str(f) + " " + point, k)
                        )
                        info["layers"].append(ob.name)
        for layer in layers:
            _key(*layer)
    finally:
        scene.frame_set(previous)
    return result


def limit_compression(
    scene,
    striker,
    garment,
    center,
    *,
    name,
    frame,
    samples=2,
    pad_radius=0.085,
    tolerance=0.00065,
):
    """Cap the first compression keys by distance to the visible contact shell.

    A body hit can be correctly pinned yet the overlying textile moves away
    from the hand. Evaluate the outer shell after skinning, and back off only
    the positive press keys. Retain layer registration and the rebound.
    """
    import bpy
    from mathutils.bvhtree import BVHTree

    layers = []
    for ob in scene.objects:
        if ob.type != "MESH" or not ob.data.shape_keys:
            continue
        k = ob.data.shape_keys.key_blocks.get(name)
        if k is not None:
            layers.append(k)
    if (
        not layers
        or garment.data.shape_keys is None
        or not garment.data.shape_keys.key_blocks.get(name)
    ):
        raise ValueError("Missing contact corrective on the requested shell")
    start = scene.frame_current
    log = []
    try:
        for i in range(samples):
            f = frame + i
            scene.frame_set(f)
            origin = np.asarray(center(i), float)
            g = bpy.context.evaluated_depsgraph_get()

            def mesh(obj):
                ev = obj.evaluated_get(g)
                p = np.empty(len(ev.data.vertices) * 3, "f")
                ev.data.vertices.foreach_get("co", p)
                m = np.asarray(ev.matrix_world)
                return p.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], ev

            skin, _ = mesh(striker)
            pad = skin[np.linalg.norm(skin - origin, axis=1) < pad_radius]
            if not len(pad):
                raise ValueError("Empty striker pad")
            gain = [k.value for k in layers]

            def gap(factor):
                for k, v in zip(layers, gain):
                    k.value = float(v * factor)
                    k.keyframe_insert(data_path="value", frame=f)
                scene.frame_set(f)
                q, ev = mesh(garment)
                use = np.linalg.norm(q - origin, axis=1) < pad_radius * 2.5
                surface = BVHTree.FromPolygons(
                    q,
                    [
                        poly.vertices[:]
                        for poly in ev.data.polygons
                        if use[poly.vertices[0]]
                    ],
                )
                return min(
                    (d for x in pad if (d := surface.find_nearest(x)[3]) is not None),
                    default=float("inf"),
                )

            if max(gain) <= 0:
                continue
            before = after = gap(1.0)
            amount = 1.0
            if before > tolerance:
                lo, hi = 0.0, 1.0
                if gap(0.0) <= tolerance:
                    for _ in range(7):
                        mid = (lo + hi) * 0.5
                        if gap(mid) <= tolerance:
                            lo = mid
                        else:
                            hi = mid
                    amount = lo
                after = gap(amount)
            log.append(
                dict(
                    frame=f,
                    before_mm=1000 * before,
                    after_mm=1000 * after,
                    retained=amount,
                )
            )
    finally:
        scene.frame_set(start)
    return log
