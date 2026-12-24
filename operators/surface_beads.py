"""Small liquid caps on rigid props. Scatter on the actual outside surface."""

import numpy as np
import bpy
from .distribution import scatter
from .pocket_prop import finish


def water(name="Condensation"):
    mat = finish(name, (0.83, 0.93, 1.0), 0.0, 0.045)
    p = mat.node_tree.nodes.get("Principled BSDF")
    p.inputs["Transmission Weight"].default_value = 1
    p.inputs["IOR"].default_value = 1.333
    return mat


def caps(
    obj,
    material,
    *,
    count,
    seed=0,
    min_radius=0.00005,
    max_radius=0.00053,
    normal=None,
    density=1.0,
    gap=0.0,
    height=0.72,
    stretch=0.24,
):
    """Metric radii. Place on the outward side of a rigid object in its local frame.
    gap accounts for a coat or the outer half of a shell modifier in world metres.
    """
    if count <= 0 or not 0 < min_radius <= max_radius or height <= 0 or stretch < 0:
        raise ValueError("Invalid bead parameters")
    me = obj.data
    me.calc_loop_triangles()
    faces = np.asarray([tuple(t.vertices) for t in me.loop_triangles])
    v = np.empty((len(me.vertices), 3), "f")
    me.vertices.foreach_get("co", v.ravel())
    W = np.asarray(obj.matrix_world.to_3x3())
    v = v @ W.T

    def unit(a):
        return a / np.maximum(1.0e-12, np.linalg.norm(a, axis=-1, keepdims=True))

    a, b, c = v[faces].transpose(1, 0, 2)
    n = unit(np.cross(b - a, c - a))
    wt = np.broadcast_to(density, len(a)).astype(float)
    if normal is not None:
        wt *= np.clip(n @ unit(W @ np.array(normal)), 0, 1)
    pts, ids, _ = scatter(v, faces, count * 4, wt, seed=seed)
    rng = np.random.default_rng(seed + 17)
    radii = min_radius + (max_radius - min_radius) * rng.random(len(pts)) ** 4.5
    chosen = []
    for i, p in enumerate(pts):
        if chosen and np.any(
            np.linalg.norm(pts[chosen] - p, axis=1)
            < (radii[chosen] + radii[i]) * (1.16 + stretch)
        ):
            continue
        chosen.append(i)
        if len(chosen) == count:
            break
    if len(chosen) < count:
        raise ValueError("Too many beads for the sampled area")
    pts, axes, r = pts[chosen], n[ids[chosen]], radii[chosen]
    aux = np.zeros_like(axes)
    aux[:, 2] = 1
    aux[np.abs(axes[:, 2]) > 0.98] = [1, 0, 0]
    side = unit(np.cross(aux, axes))
    up = unit(np.cross(axes, side))
    pts += gap * axes
    # Low contact angle near the bottom of large droplets.
    rings, sides = 5, 12
    angle = np.linspace(-0.09, np.pi / 2 - 0.086, rings)[:, None]
    phi = 2 * np.pi * np.arange(sides)[None, :] / sides
    u = np.cos(angle) * np.cos(phi)
    w = np.cos(angle) * np.sin(phi)

    def vec(v):
        return v[:, None, None, :]

    offset = (
        vec(side) * u[..., None]
        + vec(up) * w[..., None] * (1 + stretch * (r / max_radius)[:, None, None, None])
        + vec(axes) * np.sin(angle)[..., None] * height
    )
    pos = vec(pts) + r[:, None, None, None] * offset
    pos = pos.reshape(-1, 3) @ np.linalg.inv(W).T
    faces = []
    for i in range(count):
        start = i * rings * sides
        for k in range(rings - 1):
            j = start + k * sides
            for a in range(sides):
                b = (a + 1) % sides
                faces.append((j + a, j + b, j + b + sides, j + a + sides))
        faces.extend(
            [
                tuple(range(start + sides - 1, start - 1, -1)),
                tuple(range(start + (rings - 1) * sides, start + rings * sides)),
            ]
        )
    mesh = bpy.data.meshes.new("Water • " + obj.name)
    mesh.from_pydata(pos, [], faces)
    mesh.update()
    mesh.materials.append(material)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    q = bpy.data.objects.new(mesh.name, mesh)
    obj.users_collection[0].objects.link(q)
    q.parent = obj
    q.visible_shadow = False
    return q
