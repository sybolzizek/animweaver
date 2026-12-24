"""Prepend a solved ensemble beat to an animated Blender take without clearing edits."""

import numpy as np
from .partner_capture import drive


def _curves(action):
    for layer in action.layers:
        for strip in layer.strips:
            for channelbag in strip.channelbags:
                yield from channelbag.fcurves


def offset(scene, count):
    """Translate key times including handles and cue markers, once per active action."""
    if scene.frame_start != 1 or count < 1:
        raise ValueError("Expected a 1-based take and nonempty incoming motion")
    ids = [scene, scene.world]
    for obj in scene.objects:
        ids.extend((obj, obj.data, getattr(obj.data, "shape_keys", None)))
        for slot in obj.material_slots:
            if slot.material:
                ids.extend([slot.material, slot.material.node_tree])
    actions = {
        x.animation_data.action
        for x in ids
        if x and x.animation_data and x.animation_data.action
    }
    if any(a.library or any(fc.sampled_points for fc in _curves(a)) for a in actions):
        raise ValueError("Only editable keyed actions are supported")
    for a in actions:
        for fc in _curves(a):
            pts = fc.keyframe_points
            for name in ("co", "handle_left", "handle_right"):
                coords = np.empty(len(pts) * 2, np.float32)
                pts.foreach_get(name, coords)
                coords[::2] += count
                pts.foreach_set(name, coords)
            fc.update()
        a.update_tag()
    for m in scene.timeline_markers:
        m.frame += count
    scene.frame_end += count
    scene.frame_set(scene.frame_current + count)
    return len(actions)


def prepend(scene, tracks, rigs, *, stage, cast, match):
    """Borrow visibility and stage lighting from a two-person shot in the original take."""
    n = len(tracks["time"])
    if not 1 <= match <= scene.frame_end or not all(
        len(tracks[key + "_move"]) == n for key in rigs
    ):
        raise ValueError("Invalid reference frame or inconsistent clip length")
    count = offset(scene, n)
    scene.frame_set(n + match)
    for obj in cast.all_objects:
        if not obj.hide_render and obj.animation_data and obj.animation_data.action:
            if any(
                fc.data_path == "hide_render"
                for fc in _curves(obj.animation_data.action)
            ):
                obj.keyframe_insert("hide_render", frame=n)
    for obj in stage.all_objects:
        if (
            obj.type == "LIGHT"
            and obj.data.animation_data
            and obj.data.animation_data.action
        ):
            obj.data.keyframe_insert("energy", frame=n)
    for role, rig in rigs.items():
        drive(scene, rig, tracks, role, range(1, n + 1), replace=False)
    return count


def ringside(
    scene, tracks, events, *, height=2.68, lens=40.0, angle=6.0, center=0.414, pull=0.13
):
    """Side-on two-shot with distance tracking, impact recoil and projected point tracks."""
    from mathutils import Vector, Quaternion
    from .ensemble_orbit import key_window

    camera = scene.camera
    if camera.data.sensor_fit != "VERTICAL" or camera.rotation_mode != "QUATERNION":
        raise ValueError("Expected vertical sensor fit and quaternion camera")
    sensor = camera.data.sensor_height
    aspect = scene.render.resolution_x / scene.render.resolution_y
    p = tracks["A:hip"]
    b = tracks["B:hip"]
    avg = (p[:, 0] + b[:, 0]) / 2
    focus = np.convolve(
        np.pad(avg, 3, mode="edge"), np.array([1, 2, 3, 4, 3, 2, 1]) / 16, "valid"
    )
    rad = np.deg2rad(angle)
    axis = Vector((0, -np.cos(rad), np.sin(rad)))
    rows = []
    screen = {key: [] for key, q in tracks.items() if ":" in key and q.shape == p.shape}
    for i, t in enumerate(tracks["time"]):
        size = height * (
            1
            - pull
            * np.clip(1.0 - abs(p[i, 0] - b[i, 0]) / abs(p[0, 0] - b[0, 0]), 0, 1)
        )
        impulse = sum(
            e["strength"]
            * np.cos(1.2 * (t - e["frame"]))
            * np.exp(-0.44 * (t - e["frame"]))
            for e in events
            if 0 <= t - e["frame"] < 8
        )
        aim = Vector((focus[i] - 0.043 * impulse, 0, center * size + 0.022 * impulse))
        origin = aim + axis * (size * lens / sensor)
        roll = 0.009 * impulse
        rows.append((i + 1, *origin, *aim, lens, roll))
        rot = (aim - origin).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), roll)
        for key in screen:
            v = rot.inverted() @ (Vector(tracks[key][i]) - origin)
            scale = lens / (-sensor * v.z)
            screen[key].append((0.5 + v.x * scale / aspect, 0.5 - v.y * scale))
    key_window(camera, rows)
    return screen
