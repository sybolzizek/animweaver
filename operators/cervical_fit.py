"""Shoulder-driven cervical envelope for portrait_socket's two live carriers.

Coarse support follows the body and the garment. A shared material chart on
both inputs and the splice carries the high-frequency relief through the weld.
The expression cage, mandible and wrist paths remain untouched.
"""

import numpy as np
from .animated_socket import ramp
from .neck_balance import support_field
from .wardrobe_balance import rest_change
from .portrait_socket import _position
from .athlete_fit import relief_texture, _surface, _finish
from .dressed_detail import array

ATTR = "aw_cervical_chart"


def _bell(x, radius):
    return np.exp(-((x / radius) ** 2))


def _track(h):
    # The medial head rises from the manubrium. The shorter lateral head
    # blends with it as both sweep around the neck towards the mastoid.
    return 0.036 + 0.216 * np.clip(h, -0.085, 1.39) + 0.034 * ramp((h - 0.7) / 0.69)


def anatomy(x, h):
    """Half shoulder spans in X, clavicle-to-seam heights in Z."""
    u = np.sqrt(x * x + 0.00014)
    vertical = ramp((h + 0.15) / 0.27) * ramp((1.55 - h) / 0.91)
    line = _track(h)
    d = u - line
    scm = _bell(d, 0.056 + 0.013 * ramp(h)) * vertical
    lateral = _bell(d - 0.084 * ramp((0.91 - h) / 0.79), 0.076) * vertical
    groove = _bell(d + 0.079, 0.046) * vertical * ramp((h + 0.04) / 0.36)
    hollow = _bell(d - 0.155, 0.105) * _bell(h - 0.39, 0.43)
    collar = h + 0.096 - 0.29 * u + 0.044 * np.sin(6.8 * u)
    shaft = ramp((u - 0.016) / 0.094) * ramp((0.91 - u) / 0.26)
    clavicle = _bell(collar, 0.093) * shaft
    shelf = _bell(collar + 0.135, 0.087) * shaft
    fossa = _bell(collar - 0.16, 0.14) * shaft * ramp((d - 0.015) / 0.19)
    notch = _bell(u, 0.059) * _bell(h + 0.025, 0.148)
    throat = _bell(u, 0.092) * _bell(h - 0.61, 0.37)
    larynx = _bell(u, 0.056) * _bell(h - 0.735, 0.118)
    flank = _bell(u - 0.354, 0.16) * _bell(h - 0.91, 0.52)
    height = (
        0.027 * scm
        + 0.013 * lateral
        - 0.009 * groove
        - 0.011 * hollow
        + 0.030 * clavicle
        - 0.009 * shelf
        - 0.015 * fossa
        - 0.021 * notch
        + 0.011 * throat
        + 0.013 * larynx
        + 0.012 * flank
    )
    tone = 0.37 * groove + 0.29 * hollow + 0.34 * fossa + 0.30 * shelf + 0.52 * notch
    shine = 0.61 * scm + 0.26 * lateral + 0.52 * clavicle + 0.23 * larynx
    mask = ramp((1.75 - h) / 0.29) * ramp((h + 0.57) / 0.24) * ramp((0.98 - u) / 0.28)
    return height * mask, np.minimum(tone, 1) * mask, np.minimum(shine, 1) * mask


class Girdle:
    """Body-relative chart for an upright, anterior -Y character."""

    def __init__(self, shoulders, collar, seam):
        self.joints = np.asarray(shoulders, float)
        self.center = np.mean(collar, axis=0)
        self.seam = float(seam)
        self.width = abs(self.joints[0, 0] - self.joints[1, 0]) * 0.5
        self.height = self.seam - self.center[2]
        if not (self.width > 1e-5 and 0.15 < self.height / self.width < 0.82):
            raise ValueError("Expected the lower neck socket above the clavicles")

    def local(self, p):
        x, y, z = ((p - self.center) / self.width).T
        return x, y, z * (self.width / self.height)

    def support(self, p, amount):
        # The earlier three-part socket has a low rim. This two-part zip is
        # higher. Use the existing shoulder field below the rim only.
        z0 = self.joints[:, 2].mean()
        rim = np.clip(self.seam, z0 + 0.12 * self.width, z0 + 0.66 * self.width)
        q = support_field(p, self.joints, rim, lift=amount)
        x, y, h = self.local(p)
        keep = ramp((0.995 - h) / 0.67)
        trap = (
            _bell(abs(x) - 0.51, 0.27) * _bell(y - 0.14, 0.38) * ramp((h + 0.46) / 0.72)
        )
        q[:, 2] += amount * self.width * 0.74 * trap
        q[:, 0] += amount * self.width * 0.51 * trap * np.tanh(6 * x)
        return p + keep[:, None] * (q - p)

    def chart(self, p):
        x, y, h = self.local(p)
        near = ramp((0.22 - y - 0.112 * h) / 0.245)
        # Do not map the chin, lower lip or ear. The posterior skin also
        # must not receive a duplicate impression of the anterior field.
        jaw = ramp((y + 0.56 + 0.28 * ramp((1.07 - h) / 0.43)) / 0.115)
        gate = (
            near
            * jaw
            * ramp((1.55 - h) / 0.39)
            * ramp((h + 0.55) / 0.2)
            * ramp((0.99 - abs(x)) / 0.22)
        )
        return np.column_stack((0.5 + x * 0.5, (h + 0.68) / 2.54, gate))

    def contraction(self, p, side):
        x, y, h = self.local(p)
        d = side * x - _track(h)
        pulse = _bell(d, 0.098) * _bell(h - 0.50, 0.39) * self.chart(p)[:, 2]
        trap = (
            _bell(side * x - 0.47, 0.21)
            * _bell(y - 0.15, 0.37)
            * _bell(h - 0.43, 0.345)
        )
        fade = ramp((0.986 - h) / 0.27) * ramp((h + 0.10) / 0.24)
        return (
            self.width
            * fade[:, None]
            * np.stack((side * 0.017 * pulse, -0.021 * pulse, 0.021 * trap), axis=1)
        )


def _activation(body, rig, field, points, side, strength):
    """Native pose drivers read neck shortening and scapular elevation."""
    suffix = "." + side
    source = (
        "temporalis02" + suffix
        if rig.data.bones.get("temporalis02" + suffix)
        else "head"
    )
    pairs = [(source, "clavicle" + suffix), ("neck03", "upperarm01" + suffix)]
    key = body.shape_key_add(name="AW | Cervical load" + suffix, from_mix=False)
    q = field.contraction(points, 1 if side == "L" else -1)
    matrix = np.asarray(body.matrix_world.inverted() @ rig.matrix_world)[:3, :3]
    base = array(key.relative_key.data, "co")
    key.data.foreach_set("co", (base + strength * q @ matrix.T).astype("f").ravel())
    driver = key.driver_add("value").driver
    driver.type = "SCRIPTED"
    rest = []
    for name, pair in zip(("span", "reach"), pairs):
        var = driver.variables.new()
        var.type = "LOC_DIFF"
        var.name = name
        for target, bone in zip(var.targets, pair):
            target.id = rig
            target.bone_target = bone
            target.transform_space = "WORLD_SPACE"
        a, b = [rig.matrix_world @ rig.data.bones[n].head_local for n in pair]
        rest.append((a - b).length)
    driver.expression = (
        f"min(1,max(0,0.25+2.1*(1-span/{rest[0]:.9g})+1.9*(1-reach/{rest[1]:.9g})))"
    )
    return key.name


def _seat_trim(scene, rig, skin):
    """Reseat the native bound_trim chain, retaining its material and binding."""
    import bpy
    from .bound_trim import necklace

    old = scene.objects.get("Curb | gold links")
    if not old or old.parent != rig or old.parent_type != "BONE":
        return 0
    bpy.context.view_layer.update()
    p = _position(old, rig)
    center = p[np.abs(p[:, 0]) < 0.032 * np.ptp(p[:, 0])]
    if not len(center):
        return 0
    sag = rig.data.bones["neck01"].head_local.z - 0.049 - np.median(center[:, 2])
    if not 0.01 < sag < 0.20:
        return 0
    new = necklace(
        skin,
        rig,
        old.data.materials[0],
        bone=old.parent_bone,
        sag=float(sag),
        clearance=0.0045,
    )
    bpy.context.view_layer.update()
    new.data.transform(old.matrix_world.inverted() @ new.matrix_world)
    old.data = new.data
    bpy.data.objects.remove(new, do_unlink=True)
    return len(old.data.vertices)


def apply(scene, *, strength=1.0, lift=0.060, layers=None):
    """Fit a live FK portrait socket in place on an independent copy."""
    import bpy

    if not 0.05 <= strength <= 1.4 or not 0 <= lift <= 0.12:
        raise ValueError("Expected bounded cervical definition and support")
    rig = scene.objects[scene["aw_actor"]]
    face = scene.objects[scene["aw_expression_cage"]]
    skin = scene.objects[scene["aw_skin"]]
    t = skin.modifiers[0].node_group
    body = next(
        n.inputs["Object"].default_value
        for n in t.nodes
        if n.type == "OBJECT_INFO" and n.inputs["Object"].default_value != face
    )
    if body.data.attributes.get(ATTR) or not skin.data.attributes.get("aw_splice_id"):
        raise ValueError("Expected a fresh portrait_socket carrier")
    if layers is None:
        layers = [
            o
            for o in scene.objects
            if o.type == "MESH"
            and o not in (skin, body, face)
            and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers)
        ]
    save = rig.data.pose_position
    try:
        rig.data.pose_position = "REST"
        bpy.context.view_layer.update()

        def joints(name):
            return np.array(
                [rig.data.bones[name + "." + s].head_local[:] for s in "LR"]
            )

        lo, hi = [_position(o, rig, True) for o in (body, face)]
        n = len(skin.data.vertices)
        idx = np.empty(n, "i")
        upper = np.empty(n, bool)
        skin.data.attributes["aw_splice_id"].data.foreach_get("value", idx)
        skin.data.attributes["aw_top"].data.foreach_get("value", upper)

        def splice(a, b):
            p = np.empty((n, 3))
            p[upper] = b[idx[upper]]
            p[~upper] = a[idx[~upper]]
            return p

        seam = np.median(splice(lo, hi)[:, 2])
        field = Girdle(joints("upperarm01"), joints("clavicle"), seam)
        # Use the fitted skin, not an unshaped reference that ignores identity
        # keys. All shape deltas survive the support translation.
        shift = field.support(lo, lift) - lo
        rest_change(body, rig, lambda p: p + shift)
        fitted = {}
        for obj in layers:
            if obj.type != "MESH" or obj in (body, face, skin):
                continue
            heights = _position(obj, rig)[:, 2]
            if (
                heights.min() > seam
                or heights.max() < field.center[2] - field.width * 1.25
            ):
                continue
            peak = rest_change(obj, rig, lambda p: field.support(p, lift))
            if peak > 1e-5:
                fitted[obj.name] = round(float(peak), 6)
        keys = [_activation(body, rig, field, lo, side, strength) for side in "LR"]
        lower, top = field.chart(lo), field.chart(hi)
        for obj, coords in [(body, lower), (face, top), (skin, splice(lower, top))]:
            attr = obj.data.attributes.new(ATTR, "FLOAT_VECTOR", "POINT")
            attr.data.foreach_set("vector", coords.astype("f").ravel())
            obj.data.update()
        u = (np.arange(512) + 0.5) / 512
        tex = relief_texture(
            "Cervical surface",
            anatomy(*np.meshgrid((u - 0.5) * 2, u * 2.54 - 0.68)),
            span=0.16,
        )
        size = (
            field.width
            * strength
            * abs(float(rig.matrix_world.to_scale().x / skin.matrix_world.to_scale().x))
        )
        _surface(skin, tex, size * 0.16, chart_name=ATTR)
        skin.modifiers[-1].name = "Cervical relief"
        for mat in set([body.data.materials[0], face.data.materials[0]]):
            if mat and mat.node_tree:
                _finish(mat, tex, size, chart_name=ATTR)
        return dict(
            chain=_seat_trim(scene, rig, skin),
            shoulder_span=float(field.width * 2),
            seam=float(seam),
            support=float(np.linalg.norm(shift, axis=1).max()),
            fitted=fitted,
            carrier=body.name,
            drivers=keys,
            mapped=[int((a[:, 2] > 0.01).sum()) for a in (lower, top)],
        )
    finally:
        rig.data.pose_position = save
        bpy.context.view_layer.update()
