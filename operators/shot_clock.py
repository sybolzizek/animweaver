"""Shot-local source clocks for rendering, and independent environment clocks."""

import re
import math
from array import array
from bisect import bisect_right
from operator import index


def take_samples(first, last, count, *, ease=(0.0, 0.0)):
    """Map a cut's display frames to inclusive source times without frame holds.

    Call once per continuous take. Each ease value is the fraction of the shot
    used for a linear velocity ramp at that end. Zero gives constant speed.
    Integrating the ramps keeps the same speed at both joins. For a single
    frame, sample the in point. A reversed range plays backwards.
    """
    count = index(count)
    first, last = float(first), float(last)
    a, b = map(float, ease)
    if count < 1 or not all(map(math.isfinite, (first, last, a, b))):
        raise ValueError("Expected a positive count and finite shot parameters")
    if min(a, b) < 0 or a + b > 1:
        raise ValueError("Ease fractions must be non-negative and sum to at most 1")
    if count == 1:
        return (first,)
    area = 1 - (a + b) / 2

    def phase(u):
        if u < a:
            return u * u / (2 * a * area)
        if u > 1 - b:
            return 1 - (1 - u) ** 2 / (2 * b * area)
        return (u - a / 2) / area

    middle = (first + (last - first) * phase(i / (count - 1)) for i in range(1, count - 1))
    return (first, *middle, last)


def sample_window(track, time):
    """Interpolate one shot's measured crop at source time, including JSON keys.

    Refuse samples outside the track. Missing handles must not silently
    turn into still frames or interpolate into the next cut.
    """
    keys = sorted((float(t), tuple(map(float, row))) for t, row in track.items())
    if not keys or not math.isfinite(time):
        raise ValueError("Expected a window track and finite source time")
    times = [t for t, _ in keys]
    if len(set(times)) != len(keys) or any(
        len(row) != 3 or not all(map(math.isfinite, (t, *row))) or row[2] <= 0
        for t, row in keys
    ):
        raise ValueError("Expected unique times and finite x, y, positive size")
    if not times[0] <= time <= times[-1]:
        raise ValueError("Source time outside crop track")
    i = bisect_right(times, time) - 1
    left, start = keys[i]
    if left == time:
        return start
    right, end = keys[i + 1]
    u = (time - left) / (right - left)
    return tuple(x + (y - x) * u for x, y in zip(start, end))


def set_source_time(scene, time):
    """Evaluate the original animation at fractional time, including pre-roll."""
    frame = math.floor(time)
    scene.frame_set(frame, subframe=time - frame)


def key_times(frames, *channels):
    """Check the key times before Blender can merge nearby animation keys."""
    times = tuple(map(float, frames))
    requested = set(array("f", times))  # F-Curve time is single precision.
    if not times or len(requested) != len(times) or not all(map(math.isfinite, requested)):
        raise ValueError("Expected distinct finite animation key times")
    schedule = requested.copy()
    for owner, paths in channels:
        data = owner.animation_data
        if not data or not data.action:
            continue
        curves = data.action
        if hasattr(data, "action_slot"):
            if data.action_slot is None:
                continue
            from bpy_extras.anim_utils import action_get_channelbag_for_slot

            curves = action_get_channelbag_for_slot(data.action, data.action_slot)
        if curves:
            schedule.update(
                k.co.x for fc in curves.fcurves if fc.data_path in paths
                for k in fc.keyframe_points
            )
    keys = sorted(schedule)
    if any(
        b - a <= .01 and (a in requested or b in requested)
        for a, b in zip(keys, keys[1:])
    ):
        raise ValueError("Space distinct animation keys more than 0.01 frames apart")
    return times


def segments(marks):
    """Piecewise-linear source time from (frame, rate_after) with continuous joins."""
    marks = list(marks)
    if not marks or not all(math.isfinite(x) and math.isfinite(r) for x, r in marks):
        raise ValueError("Expected finite events and rates")
    if any(a[0] >= b[0] for a, b in zip(marks, marks[1:])):
        raise ValueError("Clock marks must increase")
    rate = 1.0
    terms = ["frame"]
    for f, v in marks:
        terms.append(f"{v - rate:+.8g}*max(frame-{f:g},0)")
        rate = v
    return "(" + "".join(terms) + ")"


def retime_rain(scene, marks):
    clock = segments(marks)
    edits = []
    for ob in scene.objects:
        if ob.get("aw_part") != "rain" or not ob.animation_data or ob.hide_render:
            continue
        for fc in ob.animation_data.drivers:
            if fc.data_path != "location":
                continue
            src = ob.get("aw_initial_time_" + str(fc.array_index), fc.driver.expression)
            expr = re.sub(r"\bframe\b", lambda _: clock, src)
            if len(expr) > 250:
                raise ValueError("Clock too complex for Blender driver")
            if src != expr:
                edits.append((ob, fc, src, expr))
    for ob, fc, src, expr in edits:
        ob["aw_initial_time_" + str(fc.array_index)] = src
        fc.driver.expression = expr
    return len(edits)
