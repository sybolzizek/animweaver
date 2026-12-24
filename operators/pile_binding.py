import numpy as np
from .dressed_detail import array


def spread(h, edges, steps):
    a, b = edges.T
    count = np.bincount(edges.ravel(), minlength=len(h))
    for _ in range(steps):
        total = np.bincount(a, h[b], minlength=len(h)) + np.bincount(
            b, h[a], minlength=len(h)
        )
        h = (h + total) / (1 + count)
    return h


def loft(obj, anchors, material, margin):
    from mathutils.kdtree import KDTree

    m = obj.data
    base = array(m.vertices, "co")
    normal = array(m.vertices, "normal")
    edges = array(m.edges, "vertices", 2, "i")
    tree = KDTree(sum(len(o.data.vertices) for o in anchors))
    for o in anchors:
        transform = obj.matrix_world.inverted() @ o.matrix_world
        for v in o.data.vertices:
            tree.insert(transform @ v.co, 0)
    tree.balance()
    dist = np.array([tree.find(p)[2] for p in base])
    weight = np.clip(dist / 0.042, 0, 1)
    weight *= weight * (3 - 2 * weight)
    excluded = [
        i for f in m.polygons if f.material_index != material for i in f.vertices
    ]
    weight[excluded] = 0
    keys = m.shape_keys.key_blocks
    bias = margin * weight * (1 - 0.8 * abs(normal[:, 2]))
    for key in list(keys)[1:]:
        d = array(key.data, "co") - base
        h = (d * normal).sum(1)
        wide = spread(h, edges, 26)
        movement = normal * (bias + weight * (1.28 * wide - 0.47 * h))[:, None]
        key.data.foreach_set("co", np.float32(base + d + movement).ravel())
    return bias.max()


def bind_pile(cloth, slot, material, collection, layers, seed=0):
    """Stable area sampling and post-modifier barycentric attachment for native strands."""
    from .portrait_relief import add_strands

    mesh = cloth.data
    x = array(mesh.vertices, "co")
    faces = np.array(
        [t.vertices[:] for t in mesh.loop_triangles if t.material_index == slot]
    )
    a, b, c = x[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    count = sum(i[0] for i in layers)
    ids = faces[rng.choice(len(area), count, p=area / area.sum())]
    w = rng.dirichlet([1, 1, 1], count)
    root = (x[ids] * w[:, :, None]).sum(1)
    length = np.concatenate([rng.uniform(lo, hi, n) for n, lo, hi in layers])
    radius = np.clip(0.00036 - length * 0.013, 0.00011, 0.00032)
    t = np.linspace(0, 1, 6)[None, :]
    phase = rng.uniform(0, 6.28, (count, 1))
    wave = np.sin(root @ rng.normal(size=(3, 2)) * 110)
    xy = (
        wave[:, None, :] * 0.33 * t[:, :, None]
        + np.stack(
            [
                np.sin(phase + t * 5) - np.sin(phase),
                np.cos(phase + t * 5) - np.cos(phase),
            ],
            -1,
        )
        * 0.19
    )
    offsets = length[:, None, None] * np.concatenate(
        [xy, np.broadcast_to(t, (count, 6))[:, :, None]], 2
    )
    hair = add_strands(
        "Surface pile",
        np.repeat(root[:, None, :], 6, 1),
        radius[:, None] * (1 - 0.84 * t),
        material,
        collection,
    )
    hair.matrix_world = cloth.matrix_world.copy()
    for j in range(3):
        hair.data.attributes.new("index" + str(j), "INT", "CURVE").data.foreach_set(
            "value", np.int32(ids[:, j])
        )
    hair.data.attributes.new("bary", "FLOAT_VECTOR", "CURVE").data.foreach_set(
        "vector", np.float32(w).ravel()
    )
    hair.data.attributes.new("offsets", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.float32(offsets).ravel()
    )
    attach_triangles(hair, cloth)
    return hair, ids, w


def attach_triangles(hair, cloth, *, tangent_frame=True):
    """Track evaluated cloth triangles with either local-frame or Cartesian offsets.

    The receiver can be a fiber object or a polygon mesh. Keep tiny rigid details
    from spinning with individual triangles by using Cartesian offsets for trim.
    """
    import bpy

    g = bpy.data.node_groups.new("Triangle attachment", "GeometryNodeTree")
    for io in ["INPUT", "OUTPUT"]:
        g.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )

    def new(kind):
        return g.nodes.new(kind)

    link = g.links.new

    def attr(name, kind="FLOAT_VECTOR"):
        n = new("GeometryNodeInputNamedAttribute")
        n.data_type = kind
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def vec(op, a, b=None):
        n = new("ShaderNodeVectorMath")
        n.operation = op
        link(a, n.inputs[0])
        if b is not None:
            link(b, n.inputs["Scale" if op == "SCALE" else 1])
        return n.outputs[0]

    def combine(values, weights):
        n = new("ShaderNodeSeparateXYZ")
        link(weights, n.inputs[0])
        a, b, c = [vec("SCALE", p, n.outputs[i]) for i, p in enumerate(values)]
        return vec("ADD", a, vec("ADD", b, c))

    source = new("GeometryNodeObjectInfo")
    source.transform_space = "RELATIVE"
    source.inputs["Object"].default_value = cloth
    pts = []
    for j in range(3):
        n = new("GeometryNodeSampleIndex")
        n.data_type = "FLOAT_VECTOR"
        n.domain = "POINT"
        link(source.outputs["Geometry"], n.inputs["Geometry"])
        link(new("GeometryNodeInputPosition").outputs[0], n.inputs["Value"])
        link(attr("index" + str(j), "INT"), n.inputs["Index"])
        pts.append(n.outputs["Value"])
    a, b, c = pts
    delta = attr("offsets")
    if tangent_frame:
        u = vec("NORMALIZE", vec("SUBTRACT", b, a))
        normal = vec("NORMALIZE", vec("CROSS_PRODUCT", u, vec("SUBTRACT", c, a)))
        delta = combine([u, vec("CROSS_PRODUCT", normal, u), normal], delta)
    setpos = new("GeometryNodeSetPosition")
    link(new("NodeGroupInput").outputs[0], setpos.inputs[0])
    link(vec("ADD", combine(pts, attr("bary")), delta), setpos.inputs["Position"])
    link(setpos.outputs[0], new("NodeGroupOutput").inputs[0])
    hair.modifiers.new("Surface binding", "NODES").node_group = g
    return g
