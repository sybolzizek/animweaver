"""Frame-space continuation of an inverse crop and an independently rendered RGBA shot."""

import numpy as np


def inverse_crop(width, height, scale, center, offset=(0.0, 0.0)):
    """Pixel coordinates of source center as fractions of frame width/height."""
    size = np.array([width, height], float)
    if (
        not np.isfinite([*size, scale, *center, *offset]).all()
        or np.any(size <= 0)
        or scale <= 0
    ):
        raise ValueError("invalid camera crop")
    return np.column_stack(
        [np.eye(2) * scale, size * (np.asarray(center) - scale * 0.5) + offset]
    )


def over(plate, rgba, transform):
    """Resample premultiplied color and alpha together to avoid dark motion edges."""
    import cv2

    h, w = plate.shape[:2]
    if rgba.shape != (h, w, 4) or plate.shape != (h, w, 3) or rgba.dtype != np.uint8:
        raise ValueError("expected same-size RGB plate and uint8 straight RGBA source")
    a = rgba.astype("f")
    a[:, :, 3] /= 255.0
    a[:, :, :3] *= a[:, :, 3:]
    a = cv2.warpAffine(
        a,
        transform,
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return a[:, :, :3] + plate * (1 - a[:, :, 3:])


def protect_top(
    camera, frame_size, projected_y, minimum, *, strength=1.0, softness=0.015
):
    """Add headroom by optical shift. Y is measured from the top, in frame heights.
    For non-anamorphic horizontal-fit gates. Use unshifted projections per frame.
    """
    w, h = frame_size
    if (
        not np.isfinite([w, h, projected_y, minimum, strength, softness]).all()
        or w < h
        or h <= 0
        or not 0 <= strength <= 1
        or softness < 0
        or not 0 <= minimum <= 1
        or camera.sensor_fit == "VERTICAL"
    ):
        raise ValueError("Invalid framing limits or camera fit")
    dy = minimum - projected_y
    offset = 0.5 * (dy + np.hypot(dy, softness)) * strength * h / w
    camera.shift_y += float(offset)
    return float(offset)


def two_depth_gate(
    far_z,
    near_z,
    far_depth,
    near_depth,
    width,
    frame_size,
    *,
    far_y=0.56,
    near_y=0.23,
    sensor=36.0,
    rise_limit=None,
):
    """Locked roll, horizontal view. Solve height, optical shift, lens for two depths.
    Width is measured at the far plane. Y runs from top to bottom. An optional
    height range preserves far framing, letting the foreground mark drift.
    """
    w, h = frame_size
    if not np.isfinite(
        [far_z, near_z, far_depth, near_depth, width, w, h, far_y, near_y, sensor]
    ).all():
        raise ValueError("Non-finite framing input")
    if (
        min(near_depth, width, w, h, sensor) <= 0
        or w < h
        or far_depth <= near_depth * (1 + 1e-6)
    ):
        raise ValueError("Need a horizontal gate and two positive, ordered depths")
    height = width * h / w
    ratio = far_depth / near_depth
    position = near_z + ((near_z - far_z) - (far_y - near_y) * height) / (ratio - 1)
    if rise_limit is not None:
        lo, hi = rise_limit
        if lo > hi or not np.isfinite([lo, hi]).all():
            raise ValueError("Inverted or non-finite height range")
        position = min(hi, max(lo, position))
    shift = ((far_y - 0.5) * height + far_z - position) / width
    return position, shift, sensor * far_depth / width


def coverage_interval(section, requested, available, *, min_handle=3):
    """Half-open ranges. Consume a short orphaned return when the insert covers it.
    The section is an explicit camera take, so this never crosses the following cut.
    """
    a, b = section
    i, j = requested
    x, y = available
    if not (a <= i < j <= b and x <= i < j <= y and min_handle >= 0):
        raise ValueError("Insert needs coverage in this take")
    if 0 < i - a < min_handle and x <= a:
        i = a
    if 0 < b - j < min_handle and y >= b:
        j = b
    return i, j

def split_focus_path(
    camera,
    subject,
    passing,
    position,
    forward,
    width,
    gate,
    *,
    eye_xy=(0.5, 0.56),
    height=0.14,
    turn=0.28,
    minimum_width=0.0,
):
    """Aim between a moving portrait and its foreground object, elevating the lens
    toward the eye plane. Preserve the sign of the pass and avoid extreme low angles.
    Returns near/far screen positions via the new shift and focal length."""
    import math
    from mathutils import Vector, Quaternion

    e, b, p = map(Vector, (subject, passing, position))
    axis = p - e
    axis.z = 0.0
    view = Vector(forward)
    view.z = 0.0
    if min(view.length, axis.length) < 1e-6:
        raise ValueError("Degenerate view")
    ang = math.atan2(axis.cross(view).z, axis.dot(view))
    pos = e + Quaternion((0, 0, 1), max(-0.26, min(0.26, ang * turn))) @ axis
    pos.z = e.z + height
    diff = e - pos
    rot = diff.to_track_quat("-Z", "Y")
    rot.make_compatible(camera.rotation_quaternion)
    camera.location = pos
    camera.rotation_quaternion = rot
    v = rot.inverted() @ (b - pos)
    if v.z >= -0.01:
        raise ValueError("Foreground object behind camera")
    focal = diff.length
    offset = v.xy * focal / (-v.z)
    w, h = gate
    ix, iy = eye_xy
    size = max(width, minimum_width)
    # Keep some negative space over the head if subject separation increases.
    size = max(size, min(width * 1.24, offset.y * w / (h * (iy - 0.12))))
    lens = camera.data
    lens.lens = lens.sensor_width * focal / size
    lens.dof.focus_distance = focal
    lens.shift_x = 0.5 - ix
    lens.shift_y = (iy - 0.5) * h / w
    return (ix + offset.x / size, iy - offset.y / size * w / h)


def solve_flyby(
    eye,
    projectile,
    origin,
    width,
    screen_delta,
    aspect,
    *,
    height=0.23,
    max_orbit=0.65,
    iterations=14,
):
    """Constrain two screen marks at separate depths; roll locked to world up.

    Screen delta is (projectile - eye) in normalized, top-down coordinates.
    Adjust camera azimuth/elevation on an eye-centred sphere. Lens stays fixed.
    """
    e, b, o = np.asarray([eye, projectile, origin], float)
    diff = b - e
    z = np.array([0.0, 0.0, 1.0])
    direction = o - e
    direction[2] = 0.0
    d = np.linalg.norm(direction)
    if (
        not np.isfinite([*e, *b, *o, width, *screen_delta, aspect, height]).all()
        or min(width, aspect, d) <= 1e-6
    ):
        raise ValueError("Invalid gate or camera distance")
    forward = direction / d
    side = np.cross(z, forward)

    def project(a):
        yaw, el = a
        ray = forward * np.cos(yaw) + side * np.sin(yaw)
        right = side * np.cos(yaw) - forward * np.sin(yaw)
        back = np.cos(el) * ray + np.sin(el) * z
        up = np.cross(back, right)
        depth = d - back @ diff
        if depth <= 0:
            raise ValueError("Target outside positive camera space")
        return np.array([diff @ right, -(diff @ up) * aspect]) * (
            d / width / depth
        ), e + d * back

    target = np.asarray(screen_delta)
    angles = np.array([0.0, np.arctan(height / d)])
    for _ in range(iterations):
        value, pos = project(angles)
        if np.linalg.norm(value - target) < 1.0e-6:
            break
        J = np.column_stack(
            [(project(angles + eps)[0] - value) * 1.0e5 for eps in np.eye(2) * 1.0e-5]
        )
        delta = np.linalg.solve(J.T @ J + np.eye(2) * 1.0e-5, J.T @ (target - value))
        angles = np.clip(
            angles + np.clip(delta, -0.13, 0.13),
            [-max_orbit, -0.025],
            [max_orbit, 0.42],
        )
    value, pos = project(angles)
    return pos, d, value


def axial_pass(anchor, tangent, rate, tick, *, recession):
    """Project linear 3D motion through a known image anchor at tick zero.

    Rate is screen velocity at the gate. Recession is axial speed divided by
    depth at that gate. Return pixel position and apparent relative diameter.
    """
    import numpy as np

    axis = np.asarray(tangent, float)
    center = np.asarray(anchor, float)
    if (
        axis.shape != (2,)
        or center.shape != (2,)
        or not np.isfinite([*axis, *center, rate, tick, recession]).all()
    ):
        raise ValueError("Expected finite image coordinates and motion")
    length = np.linalg.norm(axis)
    scale = 1.0 + recession * tick
    if length <= 1.0e-7 or scale <= 1.0e-7:
        raise ValueError("Missing direction or target beyond the camera plane")
    return center + axis * (tick * rate / (scale * length)), 1.0 / scale
