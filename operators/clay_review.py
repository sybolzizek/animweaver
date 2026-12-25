"""Neutral shading for a disposable Blender review session. Does not save the scene."""

import math

_SURFACES = {"MESH", "CURVE", "CURVES", "SURFACE", "FONT", "META"}


def _matte(name, rgb, roughness, specular):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bs = mat.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*rgb, 1.0)
    bs.inputs["Roughness"].default_value = roughness
    bs.inputs["Specular IOR Level"].default_value = specular
    return mat


def _replace(obj, mat, retain=()):
    # Keep a single-user data slot neutral even when a deformer reads the mesh
    # directly. Linked meshes need per-instance overrides to protect other users.
    if not obj.material_slots:
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        obj.data.materials.append(mat)
        return 1
    count = 0
    for slot in obj.material_slots:
        if slot.name.startswith(retain):
            continue
        if obj.data.users > 1 or obj.data.library:
            slot.link = "OBJECT"
        slot.material = mat
        count += 1
    return count


def square_camera(scene, source, camera, window, *, film=(1440, 608), inherit_focus=False):
    """Match a square window of a horizontal-fit perspective shot, in source pixels.

    Use a separate camera to avoid changing the animated optics. Re-rendering an
    inset this way retains the original perspective even for off-axis details.
    Window is (center_x, center_y, side) from the top left, in square pixels.
    With inherit_focus, crop the sensor gate at the original focal length.
    This keeps the physical pupil and animated focus plane in the render.
    Otherwise leave the review camera's depth of field under caller control.
    """
    x, y, size = window
    width, height = film
    data = source.data
    if (
        data.type != "PERSP"
        or data.sensor_fit == "VERTICAL"
        or not all(map(math.isfinite, (x, y, size, width, height)))
        or min(width, height, size) <= 0
    ):
        raise ValueError("Expected horizontal perspective and a positive crop size")
    if data.sensor_fit == "AUTO" and width < height:
        raise ValueError("Portrait film requires explicit horizontal sensor fit")
    if camera == source or camera.data == source.data:
        raise ValueError("Camera and data must be independent of the original")
    gate = data.sensor_width * size / width if inherit_focus else data.sensor_width
    # The sensor slider's soft maximum can be smaller than a valid film gate.
    if inherit_focus:
        sensor = camera.data.bl_rna.properties["sensor_width"]
        if not sensor.hard_min <= gate <= sensor.hard_max:
            raise ValueError("Cropped gate outside Blender sensor limits")
    camera.matrix_world = source.matrix_world.copy()
    camera.data.type = "PERSP"
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = gate
    camera.data.clip_start = data.clip_start
    camera.data.clip_end = data.clip_end
    camera.data.lens = data.lens if inherit_focus else data.lens * width / size
    if inherit_focus:
        for attr in (
            "use_dof", "focus_object", "focus_subtarget", "focus_distance",
            "aperture_fstop", "aperture_blades", "aperture_rotation", "aperture_ratio",
        ):
            setattr(camera.data.dof, attr, getattr(data.dof, attr))
    camera.data.shift_x = (data.shift_x * width + x - width / 2) / size
    camera.data.shift_y = (data.shift_y * width + height / 2 - y) / size
    scene.camera = camera
    if scene.get("_review_light_pending", False):
        _raking_light(scene, source)
        del scene["_review_light_pending"]


def _raking_light(scene, source):
    """Fix a scale-independent studio rig to the first camera's orientation."""
    import bpy
    from mathutils import Vector

    q = source.matrix_world.to_quaternion()
    for name, offset, energy, angle in (
        ("Key", (-0.82, 0.88, 1), 4.8, 0.45),
        ("Fill", (1, 0.02, 0.6), 0.81, 0.65),
        ("Edge", (0.55, 0.65, -1), 3.5, 0.43),
    ):
        data = bpy.data.lights.new("Study / " + name, type="SUN")
        data.energy, data.angle = energy, angle
        obj = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(obj)
        obj.rotation_euler = (q @ Vector(offset)).to_track_quat("Z", "Y").to_euler()


def isolation(scene, subjects, *, keep=(), ambient=0.12, studio=True):
    """Omit set surfaces. A studio pass takes its light direction from the first crop."""
    import bpy

    subjects = set(subjects)
    for obj in scene.objects:
        if obj.type == "LIGHT":
            if studio:
                obj.animation_data_clear()
                obj.hide_render = True
            obj.data.color = (1, 1, 1)
        elif obj not in subjects and (obj.type in _SURFACES or obj.type == "VOLUME"):
            obj.hide_render = True
    scene["_review_light_pending"] = studio
    sculpt(subjects, retain=keep, fiber=0.30, chalk=0.49)
    scene.world = bpy.data.worlds.new("Review / neutral")
    scene.world.color = (ambient * 0.66, ambient * 0.8, ambient)
    scene.render.film_transparent = False


def sculpt(objects, *, retain=(), fiber=0.39, chalk=0.53):
    """Override just the cast in memory. Keep optically transparent eye layers.

    The caller supplies the material prefixes to preserve (e.g. glass, pupil).
    Shared material indices and all mesh deformations remain intact.
    """

    def matte(name, value):
        return _matte(name, (value * 0.96, value * 0.987, value), 0.59, 0.26)

    base = matte("Plaster / surface", chalk)
    hair = matte("Plaster / fiber", fiber)
    count = 0
    for ob in set(objects):
        if ob.type not in _SURFACES:
            continue
        mat = hair if ob.type == "CURVES" else base
        count += _replace(ob, mat, tuple(retain))
    if not count:
        raise ValueError("No visible material slots in sculpt selection")
    return count


def coat(scene, *, stage, powers, exposure=-0.59):
    """Re-use the stage light transforms, retain cast visibility and frame animation.

    Use distinct solid materials on the set and on the performers. Replacing material
    slots, rather than converting the render to monochrome, removes bump, decals,
    emission and texture data from the review. Open a fresh file for other passes.
    """
    import bpy

    white = _matte("Chalk", (0.64, 0.66, 0.68), 0.64, 0.25)
    slate = _matte("Cyclorama", (0.075, 0.098, 0.128), 0.88, 0.25)
    scenery = set(stage.all_objects)
    for obj in scene.objects:
        if obj.type == "LIGHT":
            if obj.name not in powers:
                obj.hide_render = True
                continue
            obj.data.animation_data_clear()
            obj.data.color = (1, 1, 1)
            obj.data.energy = powers[obj.name]
        elif obj.type == "CAMERA":
            obj.data.dof.use_dof = False
        elif obj.type in _SURFACES:
            mat = slate if obj in scenery else white
            _replace(obj, mat)
    world = scene.world = bpy.data.worlds.new("Neutral skylight")
    world.color = (0.105, 0.13, 0.16)
    scene.view_settings.exposure = exposure
    scene.render.use_motion_blur = False
    scene.render.film_transparent = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
