"""Metric trim builders. Arrays live in the bind space, skins retain their rest fields."""

from math import tau
import numpy as np
from . import freeform as ff, costume_bind, fitted_streetwear as fabric


def finish(
    name, color, rough=0.45, *, metal=0.0, sheen=0.04, coat=0.05, grain=1.0, wear=0.32
):
    import bpy

    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    fabric.material(
        m,
        color=color,
        rough=rough,
        metal=bool(metal),
        skin=not bool(metal),
        tooth=grain,
        wear=wear,
        coat=coat,
        sheen=sheen,
    )
    p = m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Roughness"].default_value = 0.16 if coat > 0.3 else 0.29
    return m


class Batch:
    """Group tiny pieces by function, keep per-face materials and shared binding."""

    def __init__(self):
        self.p = []
        self.f = []
        self.mi = []
        self.palette = []
        self.count = 0

    def add(self, mat, geometry):
        xyz, f = geometry[:2]
        if mat not in self.palette:
            self.palette.append(mat)
        self.mi.extend([self.palette.index(mat)] * len(f))
        self.p.append(xyz)
        if isinstance(f, np.ndarray):
            self.f.extend((f + self.count).tolist())
        else:
            self.f.extend([tuple(int(i + self.count) for i in face) for face in f])
        self.count += len(xyz)

    def cord(self, mat, path, r, *, segments=8, depth=None, **kw):
        a = np.arange(segments) * tau / segments
        self.add(
            mat,
            ff.sweep(
                path,
                r,
                r if depth is None else depth,
                section=np.c_[np.cos(a), np.sin(a)],
                **kw,
            ),
        )

    def link(self, mat, center, axis, across, minor, **kw):
        a = np.linspace(0, tau, 49)[:, None]
        self.cord(
            mat,
            center + np.asarray(axis) * np.cos(a) + np.asarray(across) * np.sin(a),
            minor,
            segments=10,
            **kw,
        )

    def object(self, name, rig, bind, *, sub=0, transform=None):
        import bpy
        from mathutils import Matrix

        m = bpy.data.meshes.new(name)
        x = np.vstack(self.p)
        if transform:
            x = transform(x)
        if not np.isfinite(x).all():
            raise ValueError(name)
        m.from_pydata(x.tolist(), [], self.f)
        m.update()
        o = bpy.data.objects.new(name, m)
        bpy.context.collection.objects.link(o)
        for mat in self.palette:
            m.materials.append(mat)
        m.polygons.foreach_set("material_index", np.array(self.mi, "i"))
        m.polygons.foreach_set("use_smooth", np.ones(len(m.polygons), bool))
        fabric.rest_field(m, x)
        o.matrix_world = rig.matrix_world.copy()
        if isinstance(bind, str):
            costume_bind.attach(o, rig, bind)
        else:
            o.parent = rig.parent
            o.matrix_parent_inverse = Matrix.Identity(4)
            o.matrix_basis = rig.matrix_basis.copy()
            costume_bind.bind(o, rig, bind(x))
        if sub:
            mod = o.modifiers.new("Polish", "SUBSURF")
            mod.levels = 1
            mod.render_levels = sub
        return o


def braid(batch, colors, guide, radius, *, turns=None, pairs=3):
    """Opposite lays with phase-locked interlacing at every crossing."""
    guide = np.array(guide)
    length = np.linalg.norm(np.diff(guide, axis=0), axis=1).sum()
    if turns is None:
        turns = length / (radius * 6.2)
    path = ff.path(guide, max(80, int(abs(turns) * pairs * 14 + 1)))
    u, v = ff.frame(path)
    phase = np.linspace(0, turns * tau, len(path))
    batch.cord(colors[0], path[::3], radius * 0.68)
    for d in (1, -1):
        for k in range(pairs):
            theta = phase * d + tau * k / pairs
            radial = u * np.cos(theta[:, None]) + v * np.sin(theta[:, None])
            w = radius * (0.68 + d * 0.153 * np.cos(phase * pairs))
            batch.cord(
                colors[(k + int(d > 0)) % len(colors)],
                path + w[:, None] * radial,
                radius * 0.33,
                segments=8,
            )


def fringe(batch, colors, p, radius, length, *, count=42, seed=8):
    """Gather a ring of threads beneath a compact crossed stopper knot."""
    rand = np.random.default_rng(seed)
    a = np.linspace(0, tau, 49)
    for i in range(3):
        path = p + radius * np.c_[np.cos(a), np.sin(a), 0.71 * np.sin(a + i * tau / 3)]
        batch.cord(colors[i % len(colors)], path, 0.485 * radius, segments=10)
    for i in range(count):
        phi = tau * (i * 0.618034 % 1)
        t = np.linspace(0, 1, 12)
        width = radius * (0.78 + 0.93 * t**1.42) * np.sqrt((i + 0.8) / count)
        arg = phi + rand.normal(0, 0.081) * t
        path = (
            p
            + np.c_[
                np.cos(arg) * width,
                np.sin(arg) * width,
                -t * length * rand.uniform(0.91, 1.10),
            ]
        )
        batch.cord(
            colors[i % len(colors)], path, radius * 0.225 * (1 - 0.18 * t), segments=6
        )


def waist_anchor(waist, theta, ease=0.0):
    rx, ry, cy = (waist["waist_" + k] for k in ("rx", "ry", "y"))
    return np.stack(
        (
            (rx + ease) * np.sin(theta),
            cy - (ry + ease) * np.cos(theta),
            np.zeros_like(theta) + waist["waist_z"],
        ),
        -1,
    )


def sash(
    rig, waist, colors, *, bone="spine05", tie_angle=-0.82, diameter=0.023, drop=0.34
):
    """Two turns, asymmetric waist wrap, sliding hitch, weighted ends."""
    r = diameter / 2
    b = Batch()
    for sign in (-1, 1):
        a = np.linspace(tie_angle, tie_angle + tau, 260)
        p = waist_anchor(waist, a, r + 0.001)
        p[:, 2] += r * (
            -0.64
            + sign * (1.16 - 0.4 * np.cos(a - tie_angle))
            - 0.78 * np.sin(a) * np.cos(a)
            + 0.46 * np.sin(a * 2 - 0.5) * sign
        )
        length = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
        braid(b, colors, p, r, turns=round(length / (6.65 * r)))
    b.object("Sash | twin woven cord", rig, bone)
    b = Batch()
    tie = waist_anchor(waist, tie_angle, r * 2.55)
    lateral = np.array([np.cos(tie_angle), np.sin(tie_angle), 0])
    out = np.array([lateral[1], -lateral[0], 0])
    up = np.array([0, 0, 1.0])
    for j in (-1, 1):
        a = np.linspace(0, tau, 50)
        p = (
            tie
            + j * 0.65 * r * lateral
            + r
            * 1.32
            * (np.outer(np.cos(a), out) + np.outer(np.sin(a), up + j * 0.7 * lateral))
        )
        braid(b, colors, p, r * 0.84, turns=2)
        t = np.linspace(0, 1, 60)
        end = (
            tie
            + lateral * r * j
            + np.outer(
                t, lateral * r * (j * 2.5 - 1.5) - up * drop * (0.95 - 0.128 * j)
            )
        )
        end += np.outer(np.sin(t * 2.3) + t * 0.5, out * 0.047)
        end += np.outer(np.sin(t * 5 + 0.2 * j), lateral * 0.008)
        braid(b, colors, end, r * 0.95)
        fringe(b, colors, end[-1], r * 1.3, 0.083, seed=j + 5)
    b.object("Sash | knot and fringe", rig, bone)
    return tie


def flask(
    rig,
    waist,
    glaze,
    metal,
    wrap,
    *,
    angle=1.02,
    diameter=0.112,
    length=0.219,
    bone="spine05",
    profile=None,
):
    """Turn a vessel from a normalized silhouette and hang it by two crossed rings."""
    r = diameter * 0.5
    center = waist_anchor(waist, angle, 0.022)
    u = np.array([np.cos(angle), np.sin(angle), 0])
    v = np.array([np.sin(angle), -np.cos(angle), 0])
    z = np.array([0.0, 0.0, 1.0])
    b = Batch()
    b.link(metal, center, u * 0.016, z * 0.016, 0.004)
    b.link(metal, center + 0.012 * v - 0.006 * z, v * 0.02, z * 0.013, 0.0034)
    top = center + 0.028 * v - 0.012 * z
    axis = ff.unit(0.234 * v - z)
    side = ff.unit(np.cross(axis, u))

    def turn(t, radii, mat):
        a = np.arange(72) * tau / 72
        ray = np.outer(np.cos(a), u) + np.outer(np.sin(a), side)
        p = top + np.outer(t, axis * length)
        b.add(mat, ff.loft(p[:, None] + ray[None] * radii[:, None, None], cap=True))

    if profile is None:
        profile = [
            (0, 0.2),
            (0.07, 0.25),
            (0.12, 0.48),
            (0.205, 0.673),
            (0.278, 0.70),
            (0.39, 0.60),
            (0.448, 0.405),
            (0.49, 0.4),
            (0.539, 0.54),
            (0.63, 0.85),
            (0.727, 0.98),
            (0.79, 1),
            (0.88, 0.938),
            (0.96, 0.724),
            (0.995, 0.412),
            (1, 0.1),
        ]
    t = np.linspace(0, 1, 100)
    turn(t, ff.profile(profile, t).ravel() * r, glaze)
    for lo, hi, w in [
        (-0.045, 0.02, 0.18),
        (0.009, 0.048, 0.27),
        (0.052, 0.071, 0.265),
        (0.429, 0.51, 0.505),
    ]:
        t = np.linspace(lo, hi, 9)
        turn(t, r * w * (1 + 0.065 * np.sin(np.linspace(0, np.pi, len(t)))), metal)
    a = np.linspace(0, tau * 4, 180)
    centerline = top + np.outer(np.linspace(0.422, 0.52, len(a)), axis * length)
    b.cord(
        wrap,
        centerline + r * 0.539 * (np.outer(np.cos(a), u) + np.outer(np.sin(a), side)),
        0.0037,
    )
    b.object("Lacquer | flask and fittings", rig, bone, sub=1)


def necklace(body, rig, metal, *, bone="spine01", sag=0.085, clearance=0.003):
    """Follow the chest by actual ray hits, then weave alternating links in transport space."""
    import bpy
    from mathutils.bvhtree import BVHTree

    deps = bpy.context.evaluated_depsgraph_get()
    from mathutils import Vector
    bvh = BVHTree.FromObject(body, deps)
    local = body.matrix_world.inverted() @ rig.matrix_world
    back = local.inverted()
    normal_matrix = local.to_3x3().transposed()
    direction = local.to_3x3() @ Vector((0., 1., 0.))
    neck = np.asarray(rig.data.bones["neck01"].head_local)

    width = abs(rig.data.bones["shoulder01.L"].head_local.x) * 0.89
    x = np.linspace(-width, width, 120)
    z = neck[2] - 0.049 - sag * (1 - (x / width) ** 2)
    q = []
    for xx, zz in zip(x, z):
        loc, normal, _, dist = bvh.ray_cast(local @ Vector((xx, -1.0, zz)), direction.normalized(), 1.2 * direction.length)
        if loc is not None:
            q.append(np.asarray(back @ loc) + np.asarray((normal_matrix @ normal).normalized()) * clearance)
    if len(q) < 4:
        raise ValueError("necklace requires a frontal chest surface")
    path = ff.path(
        q, 1 + int(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / 0.0041)
    )
    u, v = ff.frame(path, [0, 1, 0])
    t = ff.unit(np.gradient(path, axis=0))
    b = Batch()
    for i, p in enumerate(path):
        b.link(
            metal, p, 0.003 * t[i], 0.00172 * (u[i] + (-1) ** i * v[i]) * 0.707, 0.00078
        )
    return b.object("Curb | gold links", rig, bone)
