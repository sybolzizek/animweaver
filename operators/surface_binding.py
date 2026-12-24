"""Width measured along sections of a supporting surface, independent of UV stretch."""

from math import dist
from bisect import bisect_left
from functools import lru_cache


def fitted_band(section, anchor, width, *, samples=96):
    """section(v,t) samples the cross-cut, t in [-1,1]. Anchor is in t units."""
    if width <= 0 or samples < 8:
        raise ValueError("Invalid band resolution or width")

    @lru_cache(maxsize=512)
    def row(v):
        mid = anchor(v)
        if abs(mid) >= 1:
            raise ValueError("Anchor outside panel")
        ts = [
            mid + (i / samples) * (1 - mid if i > 0 else 1 + mid)
            for i in range(-samples, samples + 1)
        ]
        pts = [section(v, t) for t in ts]
        lens = [0.0]
        for a, b in zip(pts, pts[1:]):
            lens.append(lens[-1] + dist(a, b))
        start = lens[samples] - width / 2
        if start < 0 or start + width > lens[-1]:
            raise ValueError("Panel too narrow to seat facing")
        return ts, lens, start

    def point(u, v):
        ts, lens, start = row(v)
        d = start + u * width
        i = max(1, bisect_left(lens, d))
        return section(
            v,
            ts[i - 1]
            + (ts[i] - ts[i - 1])
            * (d - lens[i - 1])
            / max(lens[i] - lens[i - 1], 1e-12),
        )

    return point


def wet_weave(material, spacing=0.003):
    """Object-space mottled yarn with a broken wet specular lobe. Metre units."""
    nt = material.node_tree
    p = nt.nodes["Principled BSDF"]

    def node(name):
        return nt.nodes.new("ShaderNode" + name)

    def put(a, b):
        nt.links.new(a, b)

    tex = node("TexCoord").outputs["Object"]
    mix = node("MixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1
    slot = p.inputs["Base Color"]
    if slot.is_linked:
        put(slot.links[0].from_socket, mix.inputs[1])
    else:
        mix.inputs[1].default_value = slot.default_value[:]
    n = node("TexNoise")
    put(tex, n.inputs[0])
    n.inputs["Scale"].default_value = 1 / spacing
    n.inputs["Detail"].default_value = 2
    ramp = node("ValToRGB")
    put(n.outputs[0], ramp.inputs[0])
    for e, t, c in zip(ramp.color_ramp.elements, [0.33, 0.68], [0.17, 2.25]):
        e.position = t
        e.color = (c, c, c, 1.0)
    put(ramp.outputs[0], mix.inputs[2])
    put(mix.outputs[0], slot)
    bump = node("Bump")
    put(n.outputs[0], bump.inputs["Height"])
    bump.inputs["Strength"].default_value = 0.74
    bump.inputs["Distance"].default_value = spacing * 0.58
    put(bump.outputs[0], p.inputs["Normal"])
    rr = node("ValToRGB")
    put(n.outputs[0], rr.inputs[0])
    for e, t, c in zip(rr.color_ramp.elements, [0.27, 0.59], [0.30, 0.81]):
        e.position = t
        e.color = (c, c, c, 1)
    put(rr.outputs[0], p.inputs["Roughness"])
    p.inputs["Specular IOR Level"].default_value = 0.24
    p.inputs["Coat Weight"].default_value = 0.012
    p.inputs["Sheen Weight"].default_value = 0.036
    return material


def mirrored_wings(plate, span=1):
    """Extend a flat background across side inspection cameras without stretching the center."""
    out = []
    for sign in (-1, 1):
        for k in range(1, span + 1):
            ob = plate.copy()
            plate.users_collection[0].objects.link(ob)
            ob.location.x += sign * k * plate.dimensions.x
            ob.scale.x *= (-1) ** k
            out.append(ob)
    return out


def inside_shell(obj, exterior):
    """Keep the marked face at the authored surface, including stitch paths."""
    from mathutils import Vector

    layers = [m for m in obj.modifiers if m.type == "SOLIDIFY"]
    if not layers:
        raise ValueError("Missing thickness layer")
    direction = obj.matrix_world.to_3x3().transposed() @ Vector(exterior)
    score = sum(p.area * p.normal.dot(direction) for p in obj.data.polygons)
    if abs(score) < 1e-10:
        raise ValueError("Ambiguous exterior; split the closed shell first")
    if score < 0:
        obj.data.flip_normals()
        obj.data.update()
    for m in layers:
        m.offset = -1.0
        m.thickness = abs(m.thickness)
    return score < 0


def cover_views(plates, views, scene, overscan=1.02):
    """Extend an upright XZ scenic flat to the camera rays, holding the floor line."""
    from mathutils import Vector

    y = (plates[0].matrix_world @ plates[0].data.vertices[0].co).y
    bounds = [ob.matrix_world @ Vector(co) for ob in plates for co in ob.bound_box]
    low = min(p.z for p in bounds)
    high = max(p.z for p in bounds)
    top = high
    left, right = min(p.x for p in bounds), max(p.x for p in bounds)
    for cam, w, h in views:
        if cam.data.type != "PERSP":
            raise ValueError("Perspective camera required")
        prev = scene.render.resolution_x, scene.render.resolution_y
        try:
            scene.render.resolution_x, scene.render.resolution_y = w, h
            for ray in cam.data.view_frame(scene=scene):
                ray.x *= overscan
                ray.y *= overscan
                r = cam.matrix_world.to_3x3() @ ray
                if r.y <= 0:
                    raise ValueError("View turned past backdrop")
                p = cam.location + r * ((y - cam.location.y) / r.y)
                if p.x < left or p.x > right:
                    raise ValueError("Add horizontal wings")
                top = max(top, p.z)
        finally:
            scene.render.resolution_x, scene.render.resolution_y = prev
    factor = (top - low) / (high - low)
    for ob in plates:
        ob.scale.z *= factor
        ob.location.z = low + (ob.location.z - low) * factor
    return factor
