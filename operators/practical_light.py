"""Common calibrated response for a practical key, sky bounce, skin and fabric."""

from . import look_response as lr
from .surface_finish import softbox


def skin(mat, *, scale=0.00112, weight=0.145, gloss=0.34):
    for p in mat.node_tree.nodes:
        if p.type == "BSDF_PRINCIPLED":
            p.inputs["Subsurface Radius"].default_value = (1.0, 0.44, 0.215)
            p.inputs["Subsurface Scale"].default_value = scale
            p.inputs["Subsurface Weight"].default_value = weight
            p.inputs["Specular IOR Level"].default_value = gloss
            lr.remap_value(p.inputs["Roughness"], 0.86, 0.048)
        if p.type == "BUMP":
            lr.remap_value(p.inputs["Strength"], 0.77)


def key_pair(
    cam, target, *, key=41.0, edge=12.0, reverse=False, warm=False, reflect=True
):
    """Mount two fixed sources in world space, once at the establishing mark."""
    from mathutils import Vector

    q = cam.matrix_world.to_quaternion()
    r = q @ Vector((1, 0, 0))
    if reverse:
        r = -r
    d = q @ Vector((0, 0, 1))
    z = Vector((0, 0, 1))
    sky = (0.69, 0.825, 1.0)
    fire = (1.0, 0.66, 0.40)
    a = softbox(
        "Window • broad return",
        target - r * 1.28 + d * 0.99 + z * 0.96,
        target,
        (1.19, 1.64),
        key,
        fire if warm else sky,
    )
    a.visible_glossy = reflect
    b = softbox(
        "Door • grazing light",
        target + r * 1.11 - d * 1.17 + z * 0.76,
        target,
        (0.57, 1.84),
        edge,
        sky if warm else fire,
    )
    return a, b


def leather(mat):
    for p in mat.node_tree.nodes:
        if p.type == "BSDF_PRINCIPLED":
            lr.remap_value(p.inputs["Roughness"], 0.86, 0.042)
            p.inputs["Coat Weight"].default_value = 0.12
            p.inputs["Coat Roughness"].default_value = 0.325
            p.inputs["Specular IOR Level"].default_value = 0.365
    lr.surface(mat, (1.5, 1.0, 0.8), 8.5, 0.0, (0.003, 0.19), sheen=0.064)


def thread(mat, *, sheen=0.17, flatten=0.69):
    for p in mat.node_tree.nodes:
        if p.type == "BSDF_PRINCIPLED":
            lr.remap_value(p.inputs["Roughness"], 0.89, 0.076)
            p.inputs["Sheen Weight"].default_value = sheen
            p.inputs["Sheen Roughness"].default_value = 0.54
            p.inputs["Metallic"].default_value = 0
        if p.type == "BUMP":
            lr.remap_value(p.inputs["Strength"], flatten)


def flag_transmission(spread):
    """Cosine flux after a tangent-linear barn door, relative to an open panel."""
    from math import tan, pi

    if not 0 < spread <= pi:
        raise ValueError("The full beam angle must be in (0, pi]")
    h = spread * 0.5
    if h < 0.001:
        return h * h / 3
    return 1 - h / tan(h)


def edge_strip(
    rig,
    bone,
    *,
    target=0.5,
    offset=(-0.52, 0.1, 0.47),
    size=(0.15, 0.64),
    power=10.0,
    color=(0.74, 0.85, 1.0),
    spread=1.0,
    name="Slot reflection",
    receivers=(),
):
    """A flagged soft strip, moving with a carrier but not with limb twist.

    Offset axes are local right, forward (-Y) and up, specified in metres.
    Power refers to an open panel. Flagging cuts spill without concentrating
    the original flux on the subject. Optional receivers limit the beam further.
    """
    from mathutils import Vector

    matrix = rig.matrix_world
    center = matrix @ rig.pose.bones[bone].head.lerp(rig.pose.bones[bone].tail, target)
    x, y, z = offset
    source = center + matrix.to_quaternion() @ Vector((x, -y, z))
    strip = softbox(
        name, source, center, size, power * flag_transmission(spread), color
    )
    strip.data.spread = spread
    strip.parent = rig
    strip.matrix_parent_inverse = matrix.inverted()
    if receivers:
        import bpy

        group = bpy.data.collections.new(name + " receivers")
        for receiver in receivers:
            group.objects.link(receiver)
        strip.light_linking.receiver_collection = group
    return strip
