"""Retime periodic environment drivers without changing the actors' scene clock."""

import re
import math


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
