"""Bake linear Mitsuba atlas corrections into Blender point attributes."""

import numpy as np


def sample_uv(field, uv):
    h, w, c = field.shape
    x, y = (uv * [w, h] - 0.5).T
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    return sum(
        field[Y.clip(0, h - 1), X.clip(0, w - 1)] * (a * b)[:, None]
        for X, a in [(i, 1 - x + i), (i + 1, x - i)]
        for Y, b in [(j, 1 - y + j), (j + 1, y - j)]
    )


def apply_fields(mesh, material, ids, uv, gate, fields, reference):
    """Non-color correction factors on top of existing Principled inputs.
    Tangent normal is transformed by the mesh UV derivatives before baking.
    """
    tree = material.node_tree
    bs = tree.nodes["Principled BSDF"]

    def attr(key, data, default=1):
        values = np.full((len(mesh.vertices), 3), default, "f")
        values[ids] = default + gate[:, None] * (data - default)
        a = mesh.attributes.new("AW " + key, "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", values.ravel())
        node = tree.nodes.new("ShaderNodeAttribute")
        node.attribute_name = a.name
        return node.outputs["Vector"]

    for i, (key, socket) in enumerate(
        [
            ("color", "Base Color"),
            ("alpha", "Roughness"),
            ("specular", "Specular IOR Level"),
            ("normal", "Normal"),
        ]
    ):
        port = bs.inputs[socket]
        node = tree.nodes.new("ShaderNodeVectorMath")
        node.label = "PRB " + key
        node.operation = "ADD" if key == "normal" else "MULTIPLY"
        if port.is_linked:
            tree.links.new(port.links[0].from_socket, node.inputs[0])
        else:
            node.inputs[0].default_value = [port.default_value] * 3
        data = sample_uv(fields[key], uv)
        if key == "normal":
            p = fields["origin"]
            a, b, c = fields["faces"].T
            e = p[b] - p[a]
            f = p[c] - p[a]
            du = uv[b] - uv[a]
            dv = uv[c] - uv[a]
            sign = np.sign(du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0])[:, None]

            def direction(vec):
                t = np.zeros_like(p)
                for j in (a, b, c):
                    np.add.at(t, j, vec * sign)
                return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-10)

            tangent = direction(e * dv[:, 1:] - f * du[:, 1:])
            bitangent = direction(f * du[:, :1] - e * dv[:, :1])
            d = tangent * (data[:, :1] * 2 - 1) + bitangent * (data[:, 1:2] * 2 - 1)
            d = d @ np.asarray(reference["to_world"]).T
            value = attr(key, d, 0)
        else:
            gain = data / reference[key]
            value = attr(key, np.sqrt(gain) if key == "alpha" else gain)
        tree.links.new(value, node.inputs[1])
        node.location = (bs.location.x - 250, bs.location.y - 200 * i)
        value.node.location = (bs.location.x - 520, bs.location.y - 200 * i)
        if key == "normal":
            norm = tree.nodes.new("ShaderNodeVectorMath")
            norm.operation = "NORMALIZE"
            tree.links.new(node.outputs[0], norm.inputs[0])
            node = norm
        tree.links.new(node.outputs[0], port)
