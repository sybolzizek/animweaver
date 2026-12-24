"""Connect a fitted shoulder cap to the two narrower tapes on the back.

The ends belong to independent evaluated meshes. Span the space between
them in a moving frame and keep both ends attached under arm rotation.
"""

import numpy as np
from .surface_panels import grid
from .surface_patches import shell_topology


def edge_pair(p, faces, start):
    """Select a continuous rear tape, excluding piping and underlayers."""
    width = np.linalg.norm(start[-1] - start[0])
    center = start.mean(0)
    if width < 1.0e-7:
        raise ValueError("Degenerate edge")
    q = (p - center) / width
    # Trim the search to the dorsal chest. Components with only a narrow
    # lateral span are stitches, piping, or an exposed edge of a larger panel.
    keep = (
        (np.abs(q[:, 0]) < 1.3)
        & (q[:, 1] > -1.35)
        & (q[:, 1] < 0.8)
        & (q[:, 2] < 0.15)
        & (q[:, 2] > -3.5)
    )
    graph = {}
    for tri in faces[keep[faces].all(1)]:
        for i in tri:
            graph.setdefault(i, set()).update(tri)
    options = []
    while graph:
        todo = {next(iter(graph))}
        found = set()
        while todo:
            i = todo.pop()
            found.add(i)
            todo.update(graph.pop(i) - found)
        idx = np.fromiter(found, int)
        h = q[idx, 2]
        if h.min() > -1.25 or h.max() < -0.44:
            continue
        group = idx[abs(h + 1.06) < 0.38]
        if len(group) < 4:
            continue
        a = q[group]
        span = np.ptp(a[:, 0])
        if not 0.25 < span < 1.04:
            continue
        # Take the outward face on each side of the destination strap.
        ends = []
        for sign in (-1, 1):
            score = a[:, 0] * sign
            cand = group[score > score.max() - 0.07]
            ends.append(cand[np.argmax(q[cand, 1])])
        options.append((abs(span - 0.56) + 0.33 * abs(a[:, 0].mean()), ends))
    if not options:
        raise ValueError("No free back strap under shoulder cap")
    return np.asarray(min(options, key=lambda row: row[0])[1])


def shell():
    """Taper, turned edge and twin cords, in units of the upper span."""
    chart, f = grid(
        np.r_[
            0,
            0.009,
            0.023,
            0.042,
            0.057,
            0.074,
            0.1,
            0.16,
            0.32,
            0.5,
            0.68,
            0.84,
            0.9,
            0.926,
            0.943,
            0.958,
            0.977,
            0.991,
            1,
        ],
        np.r_[
            0,
            0.018,
            0.04,
            0.055,
            0.076,
            0.098,
            np.linspace(0.12, 0.88, 15),
            0.91,
            0.93,
            0.95,
            0.98,
            1,
        ],
    )
    f, _ = shell_topology(f, len(chart))
    u, t = chart[:, :2].T
    across = abs(u - 0.5) * 2
    h = 0.033 + 0.197 * np.sin(np.pi * t) ** 1.33
    h += (
        0.019 * np.exp(-(((across - 0.886) / 0.038) ** 2))
        + 0.011 * np.exp(-(((t - 0.057) / 0.02) ** 2))
        - 0.017 * across**21
    )
    attr = np.c_[u, t, h]
    return np.vstack((attr, attr - [0, 0, 0.084])), f


def install(body, shoulder, rig, *, tape=0):
    """Bind one reinforced tab per shoulder after shoulder_wrap.install."""
    import bpy
    from .wardrobe_balance import bind_coordinates, transform
    from .dressed_detail import array

    p = transform(
        rig.matrix_world.inverted() @ body.matrix_world, bind_coordinates(body.data)
    )
    tops = bind_coordinates(shoulder.data)
    m = body.data
    m.calc_loop_triangles()
    tri = array(m.loop_triangles, "vertices", 3, "i")
    tri = tri[array(m.loop_triangles, "material_index", 1, "i").ravel() == tape]
    # shoulder_wrap emits two layers on each side, each with two skins.
    caps = np.arange(len(tops)).reshape(2, 2, 2, 81, -1)[:, 1, 0]
    chart, f = shell()
    corners = []
    for cap in caps:
        ix = cap[-4]
        ix = ix[np.argsort(tops[ix, 0])]
        end = edge_pair(p, tri, tops[ix])
        corners.append(np.r_[ix[0], ix[-1], end])
    data = np.repeat(corners, len(chart), axis=0)
    mesh = bpy.data.meshes.new("Back strap ends")
    mesh.from_pydata(
        np.zeros((len(data), 3)).tolist(), [], np.vstack((f, f + len(chart))).tolist()
    )
    mesh.materials.append(m.materials[tape])
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    for j in range(4):
        mesh.attributes.new("edge" + str(j), "INT", "POINT").data.foreach_set(
            "value", np.ascontiguousarray(data[:, j], "i")
        )
    for j, k in enumerate(("across", "along", "height")):
        mesh.attributes.new(k, "FLOAT", "POINT").data.foreach_set(
            "value", np.tile(chart[:, j], 2).astype("f")
        )
    mesh.update()
    obj = bpy.data.objects.new("Tapered rear bindings", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = rig
    g = bpy.data.node_groups.new("Sleeveless • end binding", "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        g.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )
    node = g.nodes.new
    link = g.links.new

    def field(k, typ="FLOAT"):
        n = node("GeometryNodeInputNamedAttribute")
        n.data_type = typ
        n.inputs["Name"].default_value = k
        return n.outputs["Attribute"]

    def vec(op, a, b=None):
        n = node("ShaderNodeVectorMath")
        n.operation = op
        link(a, n.inputs[0])
        if b is not None:
            link(b, n.inputs["Scale" if op == "SCALE" else 1])
        return n.outputs[0]

    def mix(a, b, w):
        return vec("ADD", a, vec("SCALE", vec("SUBTRACT", b, a), w))

    points = []
    for target in (shoulder, body):
        src = node("GeometryNodeObjectInfo")
        src.transform_space = "RELATIVE"
        src.inputs["Object"].default_value = target
        for j in range(2):
            n = node("GeometryNodeSampleIndex")
            n.data_type = "FLOAT_VECTOR"
            n.domain = "POINT"
            link(src.outputs["Geometry"], n.inputs["Geometry"])
            link(node("GeometryNodeInputPosition").outputs[0], n.inputs["Value"])
            link(field("edge" + str(len(points)), "INT"), n.inputs["Index"])
            points.append(n.outputs["Value"])
    a, b, c, d = points
    u, t = field("across"), field("along")
    top, foot = mix(a, b, u), mix(c, d, u)
    cross = vec("SUBTRACT", b, a)
    axis = vec("SUBTRACT", foot, top)
    normal = vec(
        "NORMALIZE", vec("CROSS_PRODUCT", mix(cross, vec("SUBTRACT", d, c), t), axis)
    )
    width = node("ShaderNodeVectorMath")
    width.operation = "LENGTH"
    link(cross, width.inputs[0])
    offset = vec("SCALE", vec("SCALE", normal, width.outputs["Value"]), field("height"))
    put = node("GeometryNodeSetPosition")
    link(node("NodeGroupInput").outputs[0], put.inputs[0])
    link(vec("ADD", mix(top, foot, t), offset), put.inputs["Position"])
    link(put.outputs[0], node("NodeGroupOutput").inputs[0])
    obj.modifiers.new("Back bridge", "NODES").node_group = g
    return obj
