"""Bend a joined, animated neck along a measured centreline, after skinning."""

import numpy as np
from .animated_socket import ramp


def subauricular(points, pivot, diameter, *, relief=0.072):
    """Continue the load-bearing side plane into the skull below each ear.

    The jaw mask for bending stops short of the earlobe. Fit this transition
    in bind space so that it stays registered to the head during axial turns.
    The upper cervical pivot and the lower socket diameter set the scale.
    """
    if diameter <= 1e-6 or not np.isfinite(diameter) or not 0 <= relief <= 0.09:
        raise ValueError("Invalid cervical scale or relief")
    p = np.asarray(points, dtype=float)
    x, y, z = ((p - np.asarray(pivot)) / diameter).T
    # Release gradually under the ramus. The anterior face, free ear
    # margin, and the two registered boundary loops remain stationary.
    radius = np.hypot(x, y)
    side = ramp((y + 0.204) / 0.238) * ramp((abs(x) - 0.069) / 0.258)
    fade = ramp((z + 0.132) / 0.196) * ramp((0.326 - z) / 0.227)
    weight = side * fade * ramp((0.663 - radius) / 0.127)
    shift = diameter * relief * weight / np.maximum(0.25, radius)
    return p - np.column_stack((x * shift, 0.705 * y * shift, np.zeros(len(x))))


def support_ear(head, bridge, rig, *, bone="DEF-spine.004", relief=0.072):
    """Fair the head side only. Keep all socket samples and poses intact."""
    from .wardrobe_balance import bind_coordinates, transform, rest_change

    pts = transform(
        rig.matrix_world.inverted() @ bridge.matrix_world, bind_coordinates(bridge.data)
    )
    if "aw_ear_relief" in head:
        raise ValueError("Subauricular transition already fitted")
    pivot = np.asarray(rig.data.bones[bone].tail_local[:])
    diameter = np.ptp(pts[:, 0])
    if pts[:, 2].max() >= pivot[2] - 0.132 * diameter:
        raise ValueError("Cervical cut too close to pivot")
    rest_change(head, rig, lambda p: subauricular(p, pivot, diameter, relief=relief))
    head["aw_ear_relief"] = float(relief)


class Sections:
    """Local section registration from the lower cut to the mastoids.

    Rest points are in the rig frame. Posed points may be in any orthonormal
    frame. The carrier moves offsets in the same space as the posed points.
    """

    def __init__(self, rest, ease, rim):
        self.origin = np.median(rim, axis=0)
        self.scale = np.ptp(rim[:, 0])
        if self.scale < 1e-6 or len(rim) < 12:
            raise ValueError("Missing lower cervical ring")
        self.rest = r = (rest - self.origin) / self.scale
        x, y, z = r.T
        # Weights supplied by the loft end at the jaw and near the ears.
        safe = ramp(ease / 0.68)
        self.w = safe * ramp((z + 0.318) / 0.327)
        self.level = np.linspace(-0.115, 0.625, 13)
        self.fits = []
        # Work with a full annulus low down and a partial one under the ear.
        # Correct for triangle density with inverse angular bin population.
        for h in self.level:
            d = (z - h) / 0.063
            ids = np.flatnonzero((abs(d) < 2.8) & (ease > 0.026))
            if len(ids) < 18:
                raise ValueError("Incomplete neck sections")
            bins = np.floor((np.arctan2(y[ids], x[ids]) + np.pi) * 12 / np.pi).astype(
                int
            )
            ww = np.exp(-(d[ids] ** 2)) * ramp(ease[ids] / 0.23)
            sample = np.sqrt(ww / np.maximum(0.15, np.bincount(bins, ww)[bins]))
            a = np.column_stack((np.ones(len(ids)), x[ids], y[ids], d[ids]))
            self.fits.append(
                (ids, np.linalg.pinv(a * sample[:, None], rcond=1e-5) * sample)
            )
        # Precompute smooth interpolants independent of camera or pose.
        dist = (self.level[None, :] - z[:, None]) / 0.061
        self.k = np.exp(-0.5 * dist**2)
        self.k /= np.maximum(self.k.sum(1, keepdims=True), 1e-18)
        phi = np.arctan2(abs(x), -y)
        # Graduated compression below the mandibular angle. Carry the
        # lateral band down to the sternum, leaving room for a front plane.
        bell = np.exp(-(((z - 0.308) / 0.278) ** 2))
        flank = ramp((phi - 0.15) / 0.92)
        end = ramp((0.676 - z) / 0.215)
        self.amount = (self.w * end)[:, None]
        self.arc = (1.0 * ramp((z + 0.151) / 0.28) * ramp((0.62 - z) / 0.235))[:, None]
        self.reduce = (0.026 + 0.087 * bell) * flank + 0.012 * bell
        scm = 0.36 + 1.31 * ramp((z + 0.287) / 0.94)
        self.detail = (
            0.024 * np.exp(-(((phi - scm) / 0.215) ** 2))
            - 0.014 * np.exp(-(((phi - scm - 0.3) / 0.25) ** 2))
        ) * np.exp(-(((z - 0.044) / 0.414) ** 2))
        self.detail -= 0.012 * np.exp(
            -(((phi - 0.34) / 0.22) ** 2) - ((z + 0.04) / 0.26) ** 2
        )
        self.detail += 0.014 * np.exp(-(((z + 0.059) / 0.145) ** 2)) * flank
        self.dist = np.hypot(x, y)

    def delta(self, posed):
        if posed.shape != self.rest.shape or not np.isfinite(posed).all():
            raise ValueError("Invalid deformed sections")
        fit = np.stack([m @ posed[i] for i, m in self.fits])
        mid = fit[:, 0]
        unit = mid[-1] - mid[0]
        unit /= max(1e-10, np.linalg.norm(unit))
        # Eliminate only the transverse part of any displacement, leaving
        # longitudinal compression along the measured spine untouched.
        shift = mid[0] + np.outer((mid - mid[0]) @ unit, unit) - mid
        u = self.k @ fit[:, 1]
        v = self.k @ fit[:, 2]
        x, y, _ = self.rest.T
        radial = x[:, None] * u + y[:, None] * v
        relief = (self.detail / np.maximum(self.dist, 0.2) - self.reduce)[:, None]
        return self.amount * (self.arc * (self.k @ shift) + relief * radial)


def _carrier(bridge, frames, samples):
    """Native shape keys store only the moving points, in bridge space."""
    import bpy

    m = bpy.data.meshes.new("Neck section corrections")
    m.from_pydata(np.zeros_like(samples[0]).tolist(), [], [])
    obj = bpy.data.objects.new("Cervical • offsets", m)
    bridge.users_collection[0].objects.link(obj)
    obj.hide_render = True
    obj.hide_set(True)
    obj.shape_key_add(name="Neutral", from_mix=False)
    for i, (t, s) in enumerate(zip(frames, samples)):
        key = obj.shape_key_add(name=f"Section {t:.3f}", from_mix=False)
        key.data.foreach_set("co", np.ascontiguousarray(s, "f").ravel())
        for j in range(max(0, i - 1), min(len(frames), i + 2)):
            key.value = float(i == j)
            key.keyframe_insert("value", frame=float(frames[j]))
    graph = bpy.data.node_groups.new("Live cervical sections", "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        graph.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )
    node = graph.nodes.new
    link = graph.links.new
    inp = node("NodeGroupInput")
    index = node("GeometryNodeInputNamedAttribute")
    index.data_type = "INT"
    index.inputs["Name"].default_value = "aw_section_id"
    src = node("GeometryNodeObjectInfo")
    src.transform_space = "ORIGINAL"
    src.inputs["Object"].default_value = obj
    read = node("GeometryNodeSampleIndex")
    read.data_type = "FLOAT_VECTOR"
    read.domain = "POINT"
    link(src.outputs["Geometry"], read.inputs["Geometry"])
    link(index.outputs["Attribute"], read.inputs["Index"])
    link(node("GeometryNodeInputPosition").outputs[0], read.inputs["Value"])
    add = node("GeometryNodeSetPosition")
    link(inp.outputs[0], add.inputs[0])
    link(read.outputs["Value"], add.inputs["Offset"])
    link(add.outputs[0], node("NodeGroupOutput").inputs[0])
    mod = bridge.modifiers.new("Section transfer", "NODES")
    mod.node_group = graph
    return obj


def install(scene, body, head, bridge, rig, times):
    """Bake a shot's measured offsets after the original animated seam.

    Supply all render exposures in ascending order, including subframes.
    No camera-space measurements, body motion edits or face retargeting.
    """
    import bpy
    from .wardrobe_balance import transform, bind_coordinates
    from .dressed_detail import array
    from .animated_socket import _attr

    frames = np.array(times, dtype=float)
    if len(frames) < 2 or not np.isfinite(frames).all() or np.any(np.diff(frames) <= 0):
        raise ValueError("Provide ordered shot times")
    if bridge.modifiers.get("Section transfer"):
        raise ValueError("Section cache already installed")

    def flag(key):
        out = np.zeros(len(bridge.data.vertices), bool)
        bridge.data.attributes[key].data.foreach_get("value", out)
        return out

    top = flag("aw_top")
    weld = flag("aw_weld")
    splice = array(bridge.data.attributes["aw_splice_id"].data, "value", 1, "i").ravel()
    coords = []
    weights = []
    maps = []
    start = 1  # Off-support vertices read the zero vector.
    for ob in [body, head, bridge]:
        p = transform(
            rig.matrix_world.inverted() @ ob.matrix_world, bind_coordinates(ob.data)
        )
        w = array(ob.data.attributes["aw_neck_ease"].data, "value", 1).ravel()
        mask = w > 0
        ids = np.zeros(len(w), "i")
        if ob == bridge:
            mask &= ~weld
            lower = weld & ~top
            ring = p[lower]
            ids[lower] = maps[0][splice[lower]]
            ids[top] = maps[1][splice[top]]
            if np.any(ids[weld] == 0):
                raise ValueError("Cervical ring outside registration")
        ids[mask] = np.arange(start, start + int(mask.sum()))
        start += int(mask.sum())
        coords.append(p[mask])
        weights.append(w[mask])
        maps.append(ids)
        _attr(ob, "aw_section_id", "INT", ids)
        ob.data.update()
    sec = Sections(np.vstack(coords), np.concatenate(weights), ring)

    def pose(f):
        scene.frame_set(int(np.floor(f)), subframe=float(f - np.floor(f)))
        dg = bpy.context.evaluated_depsgraph_get()
        m = bridge.evaluated_get(dg).data
        lookup = array(m.attributes["aw_section_id"].data, "value", 1, "i").ravel()
        sel = np.flatnonzero(lookup)
        if len(sel) != start - 1 or not np.array_equal(
            np.sort(lookup[sel]), np.arange(1, start)
        ):
            raise ValueError("Weld correspondence changed in shot")
        return array(m.vertices, "co")[sel[np.argsort(lookup[sel])]]

    samples = []
    before = {}
    tests = [0, len(frames) // 2, len(frames) - 1]
    for i, t in enumerate(frames):
        v = pose(t)
        if i in tests:
            before[i] = v
        samples.append(np.vstack(([0.0, 0.0, 0.0], sec.delta(v))).astype("f"))
    _carrier(bridge, frames, samples)
    peak = float(np.max(np.linalg.norm(samples, axis=-1)))
    error = max(
        float(np.max(np.abs(pose(frames[i]) - before[i] - samples[i][1:])))
        for i in tests
    )
    if error > max(peak * 0.001, 1.0e-6):
        raise ValueError(f"Section transfer mismatch: {error}")
    return {
        "samples": len(samples),
        "support": start - 1,
        "peak_local": peak,
        "check_local": error,
    }
