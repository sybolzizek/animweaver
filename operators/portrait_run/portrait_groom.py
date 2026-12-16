"""Transfer archived native hair paths and grow brows on the current skin."""

from pathlib import Path
import sys
import numpy as np
import bpy as b

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "surface_edit"))
from blender_rebind import SurfaceSampler


def shader(label, pigment, roughness, red=0.14):
    m = b.data.materials.new(label)
    m.use_nodes = True
    n = m.node_tree.nodes
    bs = n.new("ShaderNodeBsdfHairPrincipled")
    bs.parametrization = "MELANIN"
    for k, x in [
        ("Melanin", pigment),
        ("Melanin Redness", red),
        ("Roughness", roughness),
        ("Radial Roughness", 0.48),
        ("Random Roughness", 0.16),
        ("Random Color", 0.12),
    ]:
        if k in bs.inputs:
            bs.inputs[k].default_value = x
    m.node_tree.links.new(bs.outputs[0], n["Material Output"].inputs[0])
    return m


def installed_surface(head):
    dg = b.context.evaluated_depsgraph_get()
    ev = head.evaluated_get(dg)
    mesh = ev.to_mesh()
    mesh.calc_loop_triangles()
    p = np.empty((len(mesh.vertices), 3), "f")
    mesh.vertices.foreach_get("co", p.ravel())
    f = np.empty((len(mesh.loop_triangles), 3), "i")
    mesh.loop_triangles.foreach_get("vertices", f.ravel())
    f = f[f.max(1) < len(p)]
    # Exclude optical shells from the root projection.
    keep = np.array([t.material_index == 0 for t in mesh.loop_triangles])
    ev.to_mesh_clear()
    return SurfaceSampler(p, f[keep])


def install(d, head, cfg):
    surface = installed_surface(head)
    rng = np.random.default_rng(2516)
    stats = {}
    group = b.data.collections.new("Groom | surface bound")
    b.context.scene.collection.children.link(group)
    silk = cfg["wardrobe"] == "silk"
    dark = shader(
        "Raven silk" if silk else "Walnut",
        0.97 if silk else 0.85,
        0.375 if silk else 0.46,
    )
    brow = shader("Brow hair", 0.94, 0.54)
    stubble = shader("Whiskers", 0.9, 0.49)
    grey = shader("Silver", 0.13, 0.48, 0.035)
    ash = shader("Ash", 0.62, 0.52, 0.05)

    def add(name, x, r, material):
        if not np.isfinite(x).all():
            raise ValueError("Invalid strand")
        h = b.data.hair_curves.new(name)
        h.add_curves([x.shape[1]] * len(x))
        h.attributes["position"].data.foreach_set(
            "vector", np.ascontiguousarray(x, "f").ravel()
        )
        h.attributes.new("radius", "FLOAT", "POINT").data.foreach_set(
            "value", np.ascontiguousarray(np.broadcast_to(r, x.shape[:2]), "f").ravel()
        )
        ob = b.data.objects.new(name, h)
        group.objects.link(ob)
        h.materials.append(material)
        h.surface = head
        h.surface_uv_map = "FLAME"
        ob.parent = head
        stats[name] = len(x)

    with b.data.libraries.load(cfg["groom_file"], link=False) as (src, dest):
        dest.objects = [
            k
            for k in src.objects
            if not cfg.get("swept")
            and "guides" not in k.lower()
            and k.startswith(
                (
                    "Sweep",
                    "Crown",
                    "Underlay",
                    "Fall",
                    "Curtains",
                    "Hair",
                    "Temple locks",
                    "Lip",
                    "Beard",
                )
            )
        ]
    for obj in dest.objects:
        if obj.type != "CURVES":
            continue
        h = obj.data
        name = obj.name
        size = len(h.curves)
        data = h.attributes["position"].data
        x = np.empty((len(data), 3), "f")
        data.foreach_get("vector", x.ravel())
        x = x.reshape(size, -1, 3)
        radius = np.empty(x.shape[:2], "f")
        h.attributes["radius"].data.foreach_get("value", radius.ravel())
        b.data.objects.remove(obj, do_unlink=True)
        t = np.linspace(0.0, 1.0, x.shape[1])[None, :]
        facial = name.startswith(("Beard", "Lip"))
        if name.startswith("Curtains"):
            # Thin the lateral locks and disperse the ends instead of keeping
            # the original solid ribbon all the way to each temple.
            keep = (x[:, -1, 2] < -0.12) & (rng.random(size) < 0.37)
            if not keep.any():
                continue
            x, radius = x[keep], radius[keep]
            x[:, :, 2] -= t**2 * rng.uniform(0.12, 0.7, (len(x), 1))
            x[:, :, 0] += (
                np.sign(x[:, -1:, 0]) * t * rng.normal(0.012, 0.043, (len(x), 1))
            )
            x[:, :, 1] -= t**1.3 * rng.uniform(0.06, 0.21, (len(x), 1))
            radius *= 0.74
        if name.startswith(("Sweep", "Underlay")):
            u = rng.normal(0, 0.026, (len(x), 1))
            x[:, :, 2] += u * np.exp(-5 * t)
            x[:, :, 1] -= np.abs(u) * np.sin(t * np.pi)
        if name.startswith("Temple"):
            radius *= 0.77
        if facial:
            if name.startswith("Lip"):
                x[:, :, 2] -= 0.031
                x[:, :, 0] *= 0.94
            else:
                x[:, :, 2] -= 0.018
            material = (
                grey
                if name.endswith("002")
                else ash
                if name.endswith("001")
                else stubble
            )
        else:
            material = dark
        x, normal = surface.rebind(x, fade=1.0 if facial else 0.30, clearance=-0.0009)
        if facial:
            # Preserve strand length and keep the first segment above the skin.
            depth = np.einsum("ijk,ik->ij", x - x[:, :1], normal)
            x += (
                normal[:, None, :]
                * np.maximum(0, 0.009 * np.sqrt(t) - depth)[:, :, None]
            )
        add(name, x, radius, material)
    if cfg.get("swept"):
        from groom_pass import install as install_swept

        stats.update(install_swept(head, np.load(d / "mesh.npz")["cameras"][0]))
    if not stats:
        raise ValueError("No native hair paths in archive")
    z = np.load(d / "mesh.npz")
    M = z["cameras"][0]
    basis = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    B = M[:, :3] @ basis * 100.0
    ray = np.cross(*B)
    ray /= np.linalg.norm(ray)
    region = np.load(d / "reference.npz")["regions"]
    for side, label in enumerate((5, 6)):
        # One table of observed hair pixels per brow, independent of L/R labels.
        y, x = np.where(region == label + 1)
        if len(x) < 20:
            continue
        pick = rng.choice(len(x), 1250)
        pos = np.c_[x[pick], y[pick]] + rng.random((len(pick), 2)) - 0.5
        origins = (pos - M[:, 3]) @ np.linalg.pinv(B).T - ray * 3
        hits = [surface.tree.ray_cast(o, ray, 6.0) for o in origins.tolist()]
        valid = np.array([a[0] is not None for a in hits])
        if not valid.any():
            continue
        root = np.array([tuple(a[0]) for a in hits if a[0] is not None])
        normal = np.array([tuple(a[1]) for a in hits if a[0] is not None])
        s = np.sign(np.median(root[:, 0]))
        u = (s * pos[valid, 0] - np.min(s * x)) / np.ptp(x)
        n = len(root)
        tangent = np.c_[
            np.full(n, s),
            np.zeros(n),
            1.15 * np.exp(-4 * u) - 0.80 * u**3 + rng.normal(0, 0.16, n),
        ]
        tangent -= normal * (tangent * normal).sum(1)[:, None]
        tangent /= np.maximum(0.01, np.linalg.norm(tangent, axis=1)[:, None])
        t = np.linspace(0.0, 1.0, 10)[None, :, None]
        paths = root[:, None, :] + t * tangent[:, None, :] * rng.uniform(
            0.032, 0.075, (n, 1, 1)
        )
        paths += normal[:, None, :] * (0.011 * np.sin(t * 2.5) + 0.007 * t * t - 0.0005)
        paths[:, :, 2] -= 0.014 * t[0, :, 0] ** 2
        add(
            "Brow." + str(side),
            paths,
            rng.uniform(0.00027, 0.00057, (n, 1)) * (1 - t[0, :, 0] ** 1.6),
            brow,
        )
    if silk and not cfg.get("swept"):
        wisps(surface, rng, add, dark)
    return stats


def wisps(surface, rng, add, dark):
    # Catmull-Rom interpolation of free-ended temple groups in Blender space.
    for sign in [-1, 1]:
        guides = np.array(
            [
                [0.20, -0.34, 0.93],
                [0.37, -0.55, 1.04],
                [0.53, -0.57, 0.80],
                [0.62, -0.48, 0.51],
                [0.66, -0.37, 0.24],
                [0.68, -0.27, -0.06],
                [0.77, -0.21, -0.43],
                [0.76, -0.15, -0.85],
                [0.72, -0.14, -1.31],
                [0.83, -0.19, -1.7],
            ]
        )
        n = 1550
        a = np.tile(guides, (n, 1, 1))
        a[:, :, 0] += rng.normal(0, 0.034, (n, 1))
        a[:, :, 1] += rng.normal(0, 0.06, (n, 1))
        a[:, :, 0] *= sign
        a += rng.normal(0, 0.013, a.shape)
        a = np.concatenate([a[:, :1], a, a[:, -1:]], axis=1)
        t = np.linspace(0, 1, 48)
        s = rng.uniform(5.4, 8.95, (n, 1)) * t
        i = s.astype(int)
        j = np.arange(n)[:, None]
        u = (s - i)[:, :, None]
        v, w, x, y = [a[j, i + k] for k in range(4)]
        paths = w + 0.5 * u * (
            x - v + u * (2 * v - 5 * w + 4 * x - y + u * (3 * w - v - 3 * x + y))
        )
        paths, _ = surface.rebind(paths, fade=0.24, clearance=-0.001)
        add(
            "Loose strands " + str(sign),
            paths,
            rng.uniform(0.00021, 0.00042, (n, 1)) * (1 - t**4),
            dark,
        )
