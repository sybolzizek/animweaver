"""Visibility pass for a prolonged, framed interaction with a flexible accessory."""

import numpy as np
from .contact_corrective import _cage, _world, skin_offset, _key
from .soft_motion import smooth
from .impact_lens import _smooth


def _blocked(scene, layers, targets):
    from mathutils import Vector

    cam = scene.camera.matrix_world.translation
    count = 0
    for mark in targets:
        closest = None
        for ob in layers:
            inv = ob.matrix_world.inverted()
            hit, p, *_ = ob.ray_cast(inv @ cam, inv @ Vector(mark) - inv @ cam)
            if hit:
                d = (ob.matrix_world @ p - cam).length
                if closest is None or closest > d:
                    closest = d
        if closest is not None and closest < (cam - Vector(mark)).length - 0.002:
            count += 1
    return count


def deflect_detail(scene, layers, anchor, fingers, start, end, unit, axis=(0, 0, 1)):
    """Keep the bases bound, flatten only pile and soft edging directly under the grip.
    Assumes the interval is bounded by cuts. Apply before extracting mattes.
    """
    import bpy

    origin = scene.frame_current
    up = np.asarray(axis, float)
    up = up / np.linalg.norm(up)
    pads = np.asarray(fingers)
    scale = float(unit)
    if scale <= 0 or not np.isfinite(pads).all() or end < start:
        raise ValueError("Invalid contact")
    mid = pads.mean(0) * 0.6 + np.asarray(anchor) * 0.4
    level = (pads @ up).min() - 0.16 * scale
    graph = bpy.context.evaluated_depsgraph_get()
    before = _blocked(scene, layers, pads)
    layers_out = []
    with _cage(layers):
        for ob in layers:
            p = _world(ob, graph)
            planar = p - mid - np.outer((p - mid) @ up, up)
            radial = np.linalg.norm(planar, axis=1) / scale
            weight = 1 - smooth(0.87, 2.75, radial)
            # Compress the top of the pile progressively with a positive vertical
            # Jacobian. The roots outside the interaction radius are untouched.
            bottom = level - 1.34 * scale
            d = np.maximum(0.0, p @ up - bottom)
            pressed = (d - 1.18 * scale * np.tanh(d / (1.18 * scale))) * weight
            solved = skin_offset(ob, -np.outer(pressed, up), graph, scene)
            if solved:
                layers_out.append((ob.name, len(solved[1]), float(pressed.max())))
                _key(
                    *solved,
                    np.r_[0.0, np.ones(end - start + 1), 0.0],
                    "Grip pressure",
                    start,
                )
    scene.frame_set(origin)
    after = _blocked(scene, layers, pads)
    return dict(
        layers=layers_out, rays=len(pads), blocked_before=before, blocked_after=after
    )


def contain(scene, frames, upper, lower, *, top=0.142, bottom=0.89):
    """Minimum dolly back and vertical recenter for a close-up. No lens or pose edits."""
    from mathutils import Vector

    c = scene.camera
    focus = c.data.dof
    rows = []
    for f, a, b in zip(frames, upper, lower, strict=True):
        scene.frame_set(int(f))
        m = c.matrix_world.inverted()
        u = np.array([tuple(m @ Vector(pt)) for pt in [a, *b]])
        slope = c.data.sensor_height / c.data.lens
        back = max(
            0.0,
            (
                u[0, 1] / slope
                - (top - 0.5) * u[0, 2]
                - np.min(u[1:, 1] / slope - (bottom - 0.5) * u[1:, 2])
            )
            / (bottom - top),
        )
        # In local camera Y an upward move shifts screen points down.
        max_move = np.min((bottom - 0.5) * (back - u[1:, 2]) + u[1:, 1] / slope)
        min_move = (top - 0.5) * (back - u[0, 2]) + u[0, 1] / slope
        dy = np.clip(0.0, min_move, max_move)
        rows.append([back, dy * slope])
    corrections = _smooth(np.array(rows), 1.15)
    for f, (back, dy) in zip(frames, corrections):
        scene.frame_set(int(f))
        c.location += c.rotation_quaternion @ Vector((0, dy, back))
        c.keyframe_insert(data_path="location", frame=int(f))
        focus.focus_distance += back
        focus.keyframe_insert(data_path="focus_distance", frame=int(f))
    return corrections
