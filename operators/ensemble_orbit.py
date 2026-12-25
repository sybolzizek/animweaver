"""World-space camera splines and retiming for linked ensemble previs."""

import bpy
from mathutils import Vector, Quaternion
from .shot_clock import key_times


def timed_path(rows, f):
    """Nonuniform cubic Hermite, endpoints clamped. Last channels may be lens/roll."""
    if f <= rows[0][0]:
        return Vector(rows[0][1:])
    if f >= rows[-1][0]:
        return Vector(rows[-1][1:])
    i = next(j for j, row in enumerate(rows) if row[0] > f) - 1
    a, b, c, d = [rows[max(0, min(len(rows) - 1, i + j))] for j in (-1, 0, 1, 2)]
    width = c[0] - b[0]
    t = (f - b[0]) / width
    m = width / (c[0] - a[0])
    n = width / (d[0] - b[0])
    A, B, C, D = [Vector(row[1:]) for row in (a, b, c, d)]
    return (
        B.lerp(C, t * t * (3 - 2 * t))
        + (C - A) * (m * t * (1 - t) ** 2)
        - (D - B) * (n * t * t * (1 - t))
    )


def put(ob, name, value, frame):
    setattr(ob, name, value)
    ob.keyframe_insert(name, frame=frame)


def orbit(scene, rows):
    camera = bpy.data.objects.new(
        "Continuous orbit", bpy.data.cameras.new("Continuous orbit")
    )
    scene.collection.objects.link(camera)
    scene.timeline_markers.clear()
    scene.camera = camera
    camera.rotation_mode = "QUATERNION"
    data = camera.data
    data.clip_start = 0.026
    data.dof.use_dof = True
    data.dof.aperture_fstop = 6.3
    key_window(
        camera,
        (
            (f, *timed_path(rows, f))
            for f in range(scene.frame_start, scene.frame_end + 1)
        ),
    )
    return camera


def key_window(camera, rows):
    """Bake orbit rows at their exact source times, including subframes."""
    data = camera.data
    rows = tuple(rows)
    times = key_times(
        (row[0] for row in rows),
        (camera, ("location", "rotation_quaternion")),
        (data, ("lens", "dof.focus_distance")),
    )
    last = camera.rotation_quaternion.copy()
    for f, row in zip(times, rows):
        v = row[1:]
        origin = Vector(v[:3])
        aim = Vector(v[3:6])
        q = (aim - origin).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), v[7])
        if last and last.dot(q) < 0:
            q.negate()
        put(camera, "location", origin, f)
        put(camera, "rotation_quaternion", q, f)
        put(data, "lens", v[6], f)
        put(data.dof, "focus_distance", (aim - origin).length, f)
        last = q
    return camera
