"""Join two already posed garment sections without remeshing the source assets."""

import numpy as np
import bpy
from mathutils import Vector
from .surface_fields import snapshot
from .costume_bind import attach
from .tailored_surface import sweep


def points(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    return snapshot(obj.evaluated_get(dg))[0]


def bounds(points, trim=0.015):
    a, b = np.quantile(points, [trim, 1 - trim], axis=0)
    return (a + b) * 0.5, (b - a) * 0.5


def seat(base, upper, root, *, up_axis=2, band=0.2):
    """Translate the root in the horizontal plane, based on the two fitted widths."""
    if not 0 < band <= 1:
        raise ValueError("Invalid section")
    p = points(upper)
    top, _ = bounds(p[p[:, up_axis] <= np.quantile(p[:, up_axis], band)])
    low, _ = bounds(points(base))
    shift = low - top
    shift[up_axis] = 0
    m = root.matrix_world.copy()
    m.translation += Vector(shift)
    root.matrix_world = m
    bpy.context.view_layer.update()
    return Vector(shift)


def sleeve_between(
    base,
    upper,
    rig,
    bones,
    material,
    *,
    overlap=0.032,
    clearance=0.004,
    segments=96,
    rows=24,
    collection=None,
):
    """Fit a fabric tube from a belt to the inside of a vest. Bind in the posed frame.
    Unit is a metre. Requires Y-forward or X-forward body and upright torso at fit.
    """
    if (
        min(overlap, segments, rows) <= 0
        or segments < 12
        or rows < 3
        or len(bones) != 2
    ):
        raise ValueError("Invalid fit settings")
    a = points(base)
    b = points(upper)
    low, r0 = bounds(a)
    floor = np.quantile(b[:, 2], 0.012)
    edge = b[b[:, 2] < floor + overlap * 1.7]
    top, r1 = bounds(edge)
    if len(edge) < 12 or floor <= low[2] or min(*r0[:2], *r1[:2]) < 0.015:
        raise ValueError("Missing or inverted section")
    z0 = low[2] - min(0.75 * r0[2], overlap)
    z1 = floor + overlap
    r0 = np.maximum(0.5 * r0[:2], r0[:2] - clearance)
    r1 = np.maximum(0.7 * r0, r1[:2] - clearance)
    if (r1 > r0 * 1.85).any():
        raise ValueError("Garment edge extends beyond torso")
    length = z1 - z0
    shell = sweep(
        [
            (0, *low[:2], z0, *r0),
            (0.23, *low[:2], z0 + length * 0.23, *(r0 + clearance)),
            (0.78, *top[:2], z0 + length * 0.78, *(r1 + clearance)),
            (1, *top[:2], z1, *r1),
        ]
    )
    level = np.linspace(0, 1, rows)
    v = np.array([shell(j / segments, t) for t in level for j in range(segments)])
    f = [
        (
            i * segments + j,
            i * segments + (j + 1) % segments,
            (i + 1) * segments + (j + 1) % segments,
            (i + 1) * segments + j,
        )
        for i in range(rows - 1)
        for j in range(segments)
    ]
    mesh = bpy.data.meshes.new("Tailored waist")
    mesh.from_pydata(v, [], f)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = bpy.data.objects.new(mesh.name, mesh)
    (collection or bpy.context.scene.collection).objects.link(ob)
    mesh.materials.append(material)
    # The lower attachment carries the whole cross section. A second rest-relative
    # transform progressively replaces its motion towards the upper attachment.
    attach(ob, rig, bones[0])
    bpy.context.view_layer.update()
    g = ob.vertex_groups.new(name="Rise")
    for i, t in enumerate(level):
        a = float(t * t * (3 - 2 * t))
        g.add(list(range(i * segments, (i + 1) * segments)), a, "REPLACE")
    m = ob.modifiers.new("Two-ended fit", "HOOK")
    m.object = rig
    m.subtarget = bones[1]
    m.vertex_group = g.name
    m.falloff_type = "NONE"
    m.matrix_inverse = (
        rig.matrix_world @ rig.pose.bones[bones[1]].matrix
    ).inverted() @ ob.matrix_world
    solid = ob.modifiers.new("Lining", "SOLIDIFY")
    solid.thickness = clearance * 0.45
    bpy.context.view_layer.update()
    return ob
