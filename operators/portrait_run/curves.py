"""Native Blender curves and editable guides, adapted from the local FLAME lab."""

import bpy as b
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def install(d, portrait, color):
    s = b.context.scene

    def collection(name):
        c = b.data.collections.new(name)
        s.collection.children.link(c)
        return c

    locks = collection("Groom")
    controls = collection("Guides")
    controls.hide_render = True
    controls.hide_viewport = True

    def hair_shader():
        m = b.data.materials.new("Roasted chestnut")
        m.use_nodes = True
        nodes = m.node_tree.nodes
        nodes.remove(nodes["Principled BSDF"])
        h = nodes.new("ShaderNodeBsdfHairPrincipled")
        h.parametrization = "MELANIN"
        for k, x in [
            ("Melanin", 0.81),
            ("Melanin Redness", 0.28),
            ("Roughness", 0.35),
            ("Radial Roughness", 0.39),
            ("Random Color", 0.16),
            ("Random Roughness", 0.12),
        ]:
            h.inputs[k].default_value = x
        h.location = (-260, 100)
        m.node_tree.links.new(h.outputs[0], nodes["Material Output"].inputs[0])
        return m

    m = hair_shader()

    def co(x):
        return (x[..., [0, 2, 1]] * [0.01, -0.01, 0.01]).astype("f")

    def curves(name, p, rad, c):
        h = b.data.hair_curves.new(name)
        h.add_curves([p.shape[1]] * len(p))
        h.attributes["position"].data.foreach_set("vector", p.ravel())
        attr = h.attributes.new("radius", "FLOAT", "POINT")
        attr.data.foreach_set(
            "value", np.broadcast_to(rad, p.shape[:2]).astype("f").ravel()
        )
        ob = b.data.objects.new(name, h)
        c.objects.link(ob)
        ob.parent = portrait
        h.materials.append(m)
        h.surface = portrait
        h.surface_uv_map = "FLAME"
        return ob

    # Fit the first few samples to the actual subdivided skin, excluding ear ridges.
    dg = b.context.evaluated_depsgraph_get()
    ev = portrait.evaluated_get(dg)
    mesh = ev.to_mesh()
    pts = [p.co.copy() for p in mesh.vertices]
    allowed = [not (abs(p.x) > 0.67 and p.z < 0.36 and 0.19 < p.y < 0.82) for p in pts]
    faces = [
        tuple(f.vertices)
        for f in mesh.polygons
        if f.material_index == 0 and all(allowed[i] for i in f.vertices)
    ]
    tree = BVHTree.FromPolygons(pts, faces)
    ev.to_mesh_clear()
    origin = Vector((0, 0.53, 0.38))

    def root_fit(p):
        missing = 0
        adjust = np.zeros_like(p[:, 0])
        for i, v in enumerate(p[:, 0]):
            u = (Vector(v) - origin).normalized()
            hit = tree.ray_cast(origin + u * 2, -u, 1.75)[0]
            if hit is None:
                hit = tree.find_nearest(Vector(v))[0]
                missing += 1
            adjust[i] = hit - u * 0.008 - Vector(v)
        p[:, :5] += (
            np.clip(adjust[:, None], -0.16, 0.16)
            * np.array([1, 0.69, 0.35, 0.14, 0.035])[None, :, None]
        )
        return missing

    a = np.load(d / "groom.npz")
    stats = {}
    for name in [k[:-6] for k in a.files if k.endswith("Guides")]:
        p = co(a[name])
        g = co(a[name + "Guides"])
        missing = 0
        if name != "Bun":
            missing = root_fit(p)
            root_fit(g)
        ob = curves(name, p, a[name + "Radii"] * 0.01, locks)
        guide = curves(name + " guides", g, 0.0016, controls)
        ob["children_per_guide"] = len(p) // len(g)
        # Store an editable guide baseline for propagating sculpted deltas.
        guide.data.attributes.new(
            "rest_guide", "FLOAT_VECTOR", "POINT"
        ).data.foreach_set("vector", g.ravel())
        stats[name] = dict(strands=len(p), guides=len(g), nearest_fallback=missing)
    node = next(n for n in m.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    node.inputs["Melanin"].default_value = float(
        np.clip(1.0 - np.mean(color) * 1.55, 0.42, 0.96)
    )
    node.inputs["Roughness"].default_value = 0.4
    return stats
