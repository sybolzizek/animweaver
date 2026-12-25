"""Visibility pass for a prolonged, framed interaction with a flexible accessory."""

import numpy as np
from .contact_corrective import _cage, _world, skin_offset, _key
from .shot_clock import key_times, set_source_time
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
    Assumes a whole-frame interval bounded by cuts. The measurement may be
    at a subframe. Apply before extracting mattes.
    """
    import bpy
    from .blender_motion import _restore_frame

    if not all(float(t).is_integer() for t in (start, end)):
        raise ValueError("Grip pressure requires whole-frame start and end keys")
    start, end = int(start), int(end)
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
    with _restore_frame(scene), _cage(layers):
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
    after = _blocked(scene, layers, pads)
    return dict(
        layers=layers_out, rays=len(pads), blocked_before=before, blocked_after=after
    )


def contain(scene, frames, upper, lower, *, top=0.142, bottom=0.89):
    """Minimum dolly back and vertical recenter for a close-up. No lens or pose edits.

    Fractional exposures are allowed if distinct camera keys stay >0.01 frames apart.
    """
    from mathutils import Vector

    c = scene.camera
    if c.data.type != "PERSP" or not 0 <= top < bottom <= 1:
        raise ValueError("Expected a perspective camera and ordered screen boundaries")
    focus = c.data.dof
    frames = key_times(frames, (c, ("location",)), (c.data, ("dof.focus_distance",)))
    bounds = []
    bases = []
    for f, a, b in zip(frames, upper, lower, strict=True):
        set_source_time(scene, f)
        # Writing one sample can change the interpolation at the next one.
        bases.append((c.location.copy(), c.matrix_basis.to_quaternion(), focus.focus_distance))
        m = c.matrix_world.inverted()
        u = np.array([tuple(m @ Vector(pt)) for pt in [a, *b]])
        # Physical film gate, including sensor fit, pixel aspect and lens shift.
        gate = [p.y / -p.z for p in c.data.view_frame(scene=scene)]
        span = max(gate) - min(gate)
        high, low = max(gate) - top * span, max(gate) - bottom * span
        bounds.append((u[0, 1] + high * u[0, 2],
                       np.min(u[1:, 1] + low * u[1:, 2]), high, low))
    a, b, high, low = np.array(bounds).T
    minimum = np.maximum(0, (a - b) / (high - low))

    def recenter(dy, back):
        return np.clip(dy, a - high * back, b - low * back)

    raw = np.column_stack([minimum, recenter(0., minimum)])
    back, dy = _smooth(raw, 1.15).T
    # A short-lived peak must survive smoothing. Project the smoothed
    # movement back into each sample's admissible framing interval.
    back = np.maximum(back, minimum)
    corrections = np.column_stack([back, recenter(dy, back)])
    for f, (back, dy), (location, rotation, distance) in zip(frames, corrections, bases):
        set_source_time(scene, f)
        c.location = location + rotation @ Vector((0, dy, back))
        c.keyframe_insert(data_path="location", frame=f)
        focus.focus_distance = distance + back
        focus.keyframe_insert(data_path="focus_distance", frame=f)
    return corrections
