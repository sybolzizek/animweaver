"""Dorsal tendon and venous relief on a weighted hand.

The metacarpals define each material chart. Both the bone-relative shape key
and the finer filtered relief travel with the original skin, including when
it is joined via Geometry Nodes. No duplicate hand mesh or strand geometry.
"""

import numpy as np
from .arm_profile import _ease, _unit

_ATTR = "aw_dorsal_chart"
_KEY = "Dorsal metacarpals"


def chart(points, normals, wrist, mcp, left):
    """Return local hand projection, dorsal gate and dimensionless MCP marks."""
    p = np.asarray(points, float)
    q = np.asarray(mcp, float) - wrist
    length = np.linalg.norm(q[1:3].mean(0))
    y = _unit(q[1:3].mean(0))
    x = q[3] - q[0]
    x = _unit(x - y * x.dot(y))
    z = np.cross(y, x) * (1 if left else -1)
    if length < 1e-7 or np.linalg.norm(z) < 0.99:
        raise ValueError("Degenerate wrist or knuckles")
    axes = np.stack((x, y, z), axis=1) / length
    uv = (p - wrist) @ axes
    gate = _ease((normals @ z - 0.06) / 0.69)
    gate *= _ease((uv[:, 1] + 0.24) / 0.18) * _ease((1.33 - uv[:, 1]) / 0.18)
    gate *= _ease((0.55 - abs(uv[:, 0])) / 0.15) * _ease((0.4 - abs(uv[:, 2])) / 0.12)
    return uv[:, :2], gate, (q @ axes)[:, :2], length


def fields(u, v, marks, side=1):
    """Metacarpal volume, fine extensor and superficial vessel heights.

    The fan follows the current bind pose from the retinaculum to each MCP.
    The dorsal veins collect in the intermetacarpal gaps then branch and
    drift across the fan. Heights are relative to palm length.
    """
    broad = np.zeros_like(u)
    narrow = np.zeros_like(u)
    for i, (x, y) in enumerate(marks):
        t = v / y
        root = x * 0.46
        dx = u - (root + (x - root) * np.clip(t, -0.1, 1.18))
        along = _ease((t + 0.13) / 0.55) * _ease((1.13 - t) / 0.27)
        knot = np.exp(-0.5 * ((dx / 0.078) ** 2 + ((t - 0.948) / 0.088) ** 2))
        broad += 0.013 * knot + 0.008 * along * np.exp(-0.5 * (dx / 0.069) ** 2)
        narrow += (0.95 if i < 3 else 0.7) * along * np.exp(-0.5 * (dx / 0.034) ** 2)
    # Paired collectors meander separately. The tributary tapers at its
    # junction, so there is no doubling of the relief at a Y branch.
    gaps = (marks[1:, 0] + marks[:-1, 0]) * 0.5
    a, b, c = gaps
    radial = a * 0.63 + 0.027 * np.sin(v * 12 + side) + 0.012 * np.sin(v * 27 + 1)
    radial += (a - radial) * _ease((v - 0.54) / 0.32)
    ulnar = 0.76 * c + 0.026 * np.cos(16 * v + side) + 0.013 * np.sin(29 * v)
    fork = (
        radial
        + (b - radial) * _ease((v - 0.32) / 0.46)
        + 0.012 * np.sin(v * 26) * _ease((v - 0.32) / 0.20)
    )
    vein = np.maximum.reduce(
        [
            np.exp(-0.5 * ((u - radial) / 0.019) ** 2),
            0.78 * np.exp(-0.5 * ((u - ulnar) / 0.016) ** 2),
            0.7 * _ease((v - 0.32) / 0.15) * np.exp(-0.5 * ((u - fork) / 0.015) ** 2),
        ]
    )
    vein *= _ease((v + 0.15) / 0.34) * _ease((0.90 - v) / 0.32)
    return broad, narrow, vein


def _map(marks):
    import bpy

    n = 320
    x = (np.arange(n) + 0.5) / n
    u, v = np.meshgrid((x - 0.5) * 1.2, x * 1.7 - 0.3)
    halves = []
    for i, q in enumerate(marks):
        _, ridge, vessel = fields(u, v, q, 1 - 2 * i)
        halves.append(
            np.stack(
                (0.56 * ridge + 0.34 * vessel, vessel, ridge, np.ones_like(u)), axis=-1
            )
        )
    data = np.hstack(halves)
    pic = bpy.data.images.new("Dorsal relief", width=2 * n, height=n, alpha=False)
    pic.colorspace_settings.name = "Non-Color"
    pic.pixels.foreach_set(np.clip(data, 0, 1).astype("f").ravel())
    pic.update()
    pic.pack()
    return pic


def _mount(mat, image, length, strength):
    nt = mat.node_tree
    if any(n.type == "ATTRIBUTE" and n.attribute_name == _ATTR for n in nt.nodes):
        return

    def create(kind, x, y):
        node = nt.nodes.new("ShaderNode" + kind)
        node.location = (x, y)
        return node

    link = nt.links.new
    gate = create("Attribute", -1020, -1200)
    gate.attribute_name = _ATTR
    split = create("SeparateXYZ", -780, -1440)
    link(gate.outputs["Vector"], split.inputs[0])
    atlas = create("TexImage", -800, -1120)
    atlas.image = image
    atlas.interpolation = "Cubic"
    link(gate.outputs["Vector"], atlas.inputs["Vector"])
    mask = create("VectorMath", -440, -1200)
    mask.operation = "SCALE"
    link(atlas.outputs[0], mask.inputs[0])
    link(split.outputs["Z"], mask.inputs["Scale"])
    rgb = create("SeparateXYZ", -230, -1200)
    link(mask.outputs[0], rgb.inputs[0])
    for shader in [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]:
        bump = create("Bump", 0, -1200)
        bump.inputs["Distance"].default_value = 0.025 * length * strength
        bump.inputs["Strength"].default_value = 0.86
        link(rgb.outputs["X"], bump.inputs["Height"])
        normal = shader.inputs["Normal"]
        if normal.is_linked:
            link(normal.links[0].from_socket, bump.inputs["Normal"])
        link(bump.outputs[0], normal)
        color = shader.inputs["Base Color"]
        tone = create("MixRGB", 0, -990)
        tone.blend_type = "MULTIPLY"
        tone.inputs[2].default_value = (0.77, 0.955, 1.08, 1)
        link(rgb.outputs["Y"], tone.inputs[0])
        if color.is_linked:
            link(color.links[0].from_socket, tone.inputs[1])
        else:
            tone.inputs[1].default_value = color.default_value[:]
        link(tone.outputs[0], color)


def apply(rig, *, skin=None, strength=1.0):
    """Attach to an AnimWeaver FK rig with finger2-1 .. finger5-1, L/R."""
    if not 0 < strength <= 2:
        raise ValueError("Expected a relief gain in (0,2]")
    import bpy

    if skin is None:
        skin = next(
            o
            for o in bpy.context.scene.objects
            if o.type == "MESH"
            and o.find_armature() == rig
            and all("finger2-1." + s in o.vertex_groups for s in ("L", "R"))
        )
    m = skin.data
    if m.attributes.get(_ATTR):
        return {"skin": skin.name, "installed": True}
    if not m.shape_keys:
        skin.shape_key_add(name="Basis")
    rest = skin.shape_key_add(name="aw_hand_sample", from_mix=True)
    pos = np.array([v.co[:] for v in rest.data])
    skin.shape_key_remove(rest)
    normal = np.array([v.normal[:] for v in m.vertices])
    delta = np.zeros_like(pos)
    coords = np.zeros_like(pos)
    charts = []
    lengths = []
    transform = skin.matrix_world.inverted() @ rig.matrix_world
    for i, side in enumerate(("L", "R")):

        def head(name):
            return np.array(transform @ rig.data.bones[name + "." + side].head_local)

        mcp = np.array([head(f"finger{d}-1") for d in range(2, 6)])
        uv, gate, q, L = chart(pos, normal, head("wrist"), mcp, i == 0)
        # Leave spare texels around the gate for interpolation after subdivision.
        ids = (abs(uv[:, 0]) < 0.85) & (uv[:, 1] > -0.6) & (uv[:, 1] < 1.7)
        groups = {
            g.index
            for g in skin.vertex_groups
            if g.name.endswith("." + side)
            and g.name.startswith(("wrist", "lowerarm", "finger", "metacarpal"))
        }
        ids &= np.array(
            [
                any(g.group in groups and g.weight > 0 for g in v.groups)
                for v in m.vertices
            ]
        )
        u, v = uv[ids].T
        coords[ids] = np.stack(
            ((i + 0.5 + u / 1.2) * 0.5, (v + 0.3) / 1.7, gate[ids]), axis=1
        )
        broad, _, _ = fields(u, v, q)
        delta[ids] = normal[ids] * (L * strength * broad * gate[ids])[:, None]
        charts.append(q)
        lengths.append(L)
    if np.count_nonzero(coords[:, 2]) < 12:
        raise ValueError("Insufficient dorsal skin coverage")
    key = skin.shape_key_add(name=_KEY, from_mix=False)
    key.data.foreach_set(
        "co",
        (np.array([v.co[:] for v in key.relative_key.data]) + delta)
        .astype("f")
        .ravel(),
    )
    key.value = 1.0
    attr = m.attributes.new(_ATTR, "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", coords.astype("f").ravel())
    image = _map(charts)
    for mat in set(m.materials):
        if mat and mat.node_tree:
            _mount(mat, image, float(np.mean(lengths)), strength)
    m.update()
    return {
        "skin": skin.name,
        "dorsal": int(np.count_nonzero(coords[:, 2])),
        "peak": float(np.max(np.linalg.norm(delta, axis=1))),
    }
