"""Editable native Blender rig, using the fitted joints and skin weights."""

import bpy as b
import numpy as np
from mathutils import Vector

BONES = ("Torso", "Neck", "Jaw", "Eye.L", "Eye.R")


def attach_lids(obj, head, deltas, rest):
    """Drive lash roots and both margins from the same vertex displacements as skin."""
    points = []
    roots = []
    for spline in obj.data.splines:
        p = [tuple(k.co)[:3] for k in spline.points]
        points.extend(p)
        roots.extend([p[0]] * len(p) if obj.name == "Cilia" else p)
    basis = np.array(points)
    v, indices = np.unique(roots, axis=0, return_inverse=True)
    idx = []
    wt = []
    for a in np.array_split(v, 1 + len(v) // 64):
        sq = np.sum((a[:, None, :] - rest[None, :3931]) ** 2, axis=2)
        near = np.argpartition(sq, 3, axis=1)[:, :4]
        w = 1 / (1.0e-6 + np.take_along_axis(sq, near, axis=1))
        idx.append(near)
        wt.append(w / w.sum(axis=1, keepdims=True))
    near = np.vstack(idx)
    w = np.vstack(wt)
    obj.shape_key_add(name="Basis")
    for name, field in deltas.items():
        shift = (field[near] * w[:, :, None]).sum(1)[indices]
        if np.max(np.abs(shift)) < 0.000005:
            continue
        key = obj.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", np.ascontiguousarray(basis + shift, "f").ravel())
        key.slider_min = -3
        key.slider_max = 3
        key.value = 0.0
        driver = key.driver_add("value").driver
        driver.type = "AVERAGE"
        variable = driver.variables.new()
        variable.type = "SINGLE_PROP"
        target = variable.targets[0]
        target.id_type = "KEY"
        target.id = head.data.shape_keys
        target.data_path = 'key_blocks["' + name + '"].value'


def install(d, head, co, vertices):
    from operators.costume_bind import attach, bind

    controls = np.load(d / "controls.npz")
    joints = co(controls["joints"])
    weights = controls["weights"]
    rest = co(vertices)
    arm = b.data.armatures.new("Portrait rig")
    rig = b.data.objects.new("Portrait rig", arm)
    b.context.collection.objects.link(rig)
    b.ops.object.select_all(action="DESELECT")
    b.context.view_layer.objects.active = rig
    rig.select_set(True)
    b.ops.object.mode_set(mode="EDIT")
    for i, name in enumerate(BONES):
        bone = arm.edit_bones.new(name)
        bone.head = Vector(joints[i])
        bone.tail = bone.head + Vector((0.0, [0.42, 0.44, 0.64, 0.18, 0.18][i], 0.0))
        if i:
            bone.parent = arm.edit_bones["Torso" if i == 1 else "Neck"]
    b.ops.object.mode_set(mode="OBJECT")
    arm.display_type = "STICK"
    rig.show_in_front = True
    for name in BONES:
        bone = rig.pose.bones[name]
        bone.rotation_mode = "XYZ"
    mod = bind(head, rig, dict(zip(BONES, weights.T)))
    mod.name = "Head and neck"
    head.parent = rig
    head["aw_part"] = "face"
    deltas = {
        name: co(controls[name]) for name in ["Blink_L", "Blink_R", "Smile", "UpperLip"]
    }
    for i, field in enumerate(controls["expression"]):
        delta = np.zeros_like(rest)
        delta[:3931] = co(field)
        deltas[f"Expression_{i:03}"] = delta
    for name, field in deltas.items():
        key = head.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", np.ascontiguousarray(rest + field, "f").ravel())
        if name.startswith("Expression"):
            key.slider_min = -3
            key.slider_max = 3
        key.value = 0.0
    b.context.view_layer.update()
    for ob in list(head.children):
        if ob.name in ("Cilia", "Waterline", "Upper margin"):
            attach_lids(ob, head, deltas, rest)
        # Remove the static exporter’s legacy jaw driver before bone parenting.
        if ob.name in ("Tongue", "Lower"):
            ob.driver_remove("rotation_euler", 0)
        target = {
            "Tongue": "Jaw",
            "Lower": "Jaw",
            "Cornea": "Eye.L",
            "Cornea.001": "Eye.R",
        }.get(ob.name, "Neck")
        attach(ob, rig, target)
        ob["aw_part"] = "groom" if ob.type == "CURVES" else "face"
    head.active_shape_key_index = 0
    for key in list(head.data.shape_keys.key_blocks)[1:]:
        key.value = 0.0
    b.context.view_layer.update()
    return rig


def portrait_collection(rig):
    """Library asset without preview clothing, hidden guides, cameras or lighting."""
    portrait = b.data.collections.new("AnimWeaver Portrait")
    portrait["aw_portrait"] = True
    portrait.use_fake_user = True
    for part in (rig, *rig.children_recursive):
        if part.hide_render or (part.users_collection and all(c.hide_render for c in part.users_collection)):
            continue
        if part.type == "CURVES" and "rest_guide" in part.data.attributes:
            continue
        portrait.objects.link(part)
    return portrait


def check_rest(head, expected):
    mod = head.modifiers["Smooth surface"]
    previous = mod.show_viewport
    relief = head.modifiers.get("Reference relief")
    prior = relief.show_viewport if relief else False
    try:
        if relief:
            relief.show_viewport = False
        mod.show_viewport = False
        b.context.view_layer.update()
        mesh = head.evaluated_get(b.context.evaluated_depsgraph_get()).data
        actual = np.empty((len(mesh.vertices), 3), "f")
        mesh.vertices.foreach_get("co", actual.ravel())
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2.0e-6)
        if any(
            abs(k.value) > 1.0e-7 for k in list(head.data.shape_keys.key_blocks)[1:]
        ):
            raise ValueError("Nonzero expression at rest")
    finally:
        mod.show_viewport = previous
        if relief:
            relief.show_viewport = prior
        b.context.view_layer.update()
