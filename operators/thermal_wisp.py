"""Small steady volumetric plume. All distances in metres. No fluid cache."""

import bpy
from mathutils import Vector
from .look_response import node
from .asset_structure import solid


def plume(
    socket, *, height=0.156, drift=(-0.06, 0.03), radius=0.0022, strength=28.0, seed=0.0
):
    if height <= 0 or radius <= 0 or strength < 0:
        raise ValueError("Nonpositive wisp dimensions")
    ext = Vector((abs(drift[0]) + height * 0.31, abs(drift[1]) + height * 0.31, height))
    corners = [
        (x * ext.x, y * ext.y, z * height)
        for z in [0, 1]
        for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    faces = [
        (0, 1, 2, 3),
        (4, 7, 6, 5),
        *((j, (j + 1) % 4, (j + 1) % 4 + 4, j + 4) for j in range(4)),
    ]
    mat = bpy.data.materials.new("Suspended smoke")
    mat.use_nodes = True
    ob = solid("Smoke • world vertical", corners, faces, mat)
    ob.display_type = "WIRE"
    ob.visible_shadow = False
    lock = ob.constraints.new("COPY_LOCATION")
    lock.target = socket
    t = mat.node_tree
    t.nodes.clear()
    link = t.links.new

    def calc(op, *xs):
        n = node(t, "Math")
        n.operation = op
        for j, x in enumerate(xs):
            if isinstance(x, (int, float)):
                n.inputs[j].default_value = x
            else:
                link(x, n.inputs[j])
        return n.outputs[0]

    def mul(x, y):
        return calc("MULTIPLY", x, y)

    def add(x, y):
        return calc("ADD", x, y)

    def sub(x, y):
        return calc("SUBTRACT", x, y)

    loc = node(t, "TexCoord").outputs["Object"]
    x, y, z = node(t, "SeparateXYZ", Vector=loc).outputs[:]
    u = mul(z, 1.0 / height)
    t2 = mul(u, u)

    def noise(freq):
        a = node(
            t, "TexNoise", Vector=loc, Scale=freq / height, Detail=3.4, Distortion=0.32
        )
        a.noise_dimensions = "4D"
        a.inputs["W"].default_value = seed
        return node(t, "SeparateXYZ", Vector=a.outputs["Color"]).outputs

    large, small = noise(3.3), noise(9.7)
    width = add(radius, mul(0.084 * height, u))

    def center(a, i):
        motion = add(mul(0.49, sub(large[i], 0.5)), mul(0.17, sub(small[i], 0.5)))
        return sub(a, add(mul(drift[i], t2), mul(z, motion)))

    dx = center(x, 0)
    dy = center(y, 1)
    dist = calc("DIVIDE", add(mul(dx, dx), mul(dy, dy)), mul(width, width))
    rad = calc("EXPONENT", mul(-1.61, dist))
    gain = mul(
        strength, mul(calc("POWER", sub(1, u), 2.3), add(0.55, mul(1.3, large[2])))
    )
    density = mul(gain, rad)
    p = node(
        t,
        "VolumeScatter",
        Density=density,
        Color=(0.76, 0.82, 0.95, 1),
        Anisotropy=0.24,
    )
    link(p.outputs[0], node(t, "OutputMaterial").inputs["Volume"])
    return ob
