"""Shorten the exposed throat at the support, preserving skull and wrist paths."""

import numpy as np
from .animated_socket import ramp


def support_field(points, shoulders, rim_height, *, lift=0.123, influence=None):
    """Rest-space deformation shared by torso, fitted clothes, socket and head.

    +Z up, -Y anterior. lift is measured in half shoulder spans. The rest
    tangent at the upper end is vertical, so the jaw keeps its silhouette.
    """
    pair = np.asarray(shoulders, float)
    if pair.shape != (2, 3) or not np.isfinite(pair).all() or not 0 <= lift <= 0.16:
        raise ValueError("Expected two shoulder pivots and lift in [0,.16]")
    width = abs(pair[1, 0] - pair[0, 0]) * 0.5
    origin = pair.mean(0)
    if (
        width < 1e-7
        or not np.isfinite(rim_height)
        or not 0.08 < (rim_height - origin[2]) / width < 0.68
    ):
        raise ValueError("Check shoulder pivots and lower cervical rim")
    p = np.array(points, float, copy=True)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite rest-space points of shape (N,3)")
    x, y, z = ((p - origin) / width).T.copy()
    u = abs(x)
    h = (p[:, 2] - rim_height) / width
    # Feather across the deltoid, leaving the distal upper arm untouched.
    cap = 1 - 0.42 * ramp((u - 0.31) / 0.67) - 0.58 * ramp((u - 0.98) / 0.45)
    support = ramp((z + 0.98) / 1.09) * ramp((1.1 - abs(y)) / 0.48)
    support[u >= 1.43] = 0.0
    neck = ramp((0.395 - h) / 0.475)
    if influence is not None:
        mask = np.asarray(influence, float)
        if mask.shape != h.shape or not np.isfinite(mask).all():
            raise ValueError("One finite cervical weight required per vertex")
        neck *= ramp(mask / 0.68)
    w = lift * width * support * neck
    # Carry the upper trapezius into the acromion, and define a shallow
    # supraclavicular fossa on the front only. Apply to garments too.
    trap = np.exp(-(((u - 0.407) / 0.159) ** 2) - ((y - 0.063) / 0.30) ** 2)
    p[:, 2] += w * (cap + 0.153 * trap)
    curve = z - 0.068 - 0.165 * u
    trough = np.exp(-(((curve - 0.069) / 0.078) ** 2))
    ridge = np.exp(-(((curve + 0.038) / 0.068) ** 2))
    p[:, 1] += (
        w
        * (0.118 * trough - 0.081 * ridge)
        * ramp((u - 0.038) / 0.24)
        * ramp((0.98 - u) / 0.36)
        * ramp((-y - 0.06) / 0.23)
    )
    return p


def install(
    body, head, bridge, rig, *, pivots=("DEF-shoulder.L", "DEF-shoulder.R"), lift=0.123
):
    """Rebalance an existing cervical_surface in one pass without reindexing."""
    from .wardrobe_balance import bind_coordinates, transform, rest_change
    from .dressed_detail import array

    if "aw_throat_lift" in bridge:
        raise ValueError("Support already fitted")
    joints = np.asarray([rig.data.bones[k].tail_local[:] for k in pivots])
    co = transform(
        rig.matrix_world.inverted() @ bridge.matrix_world, bind_coordinates(bridge.data)
    )

    def read(name):
        flag = np.zeros(len(co), bool)
        bridge.data.attributes[name].data.foreach_get("value", flag)
        return flag

    low = read("aw_weld") & ~read("aw_top")
    if not low.any():
        raise ValueError("Missing lower rim of the cervical join")
    level = np.median(co[low, 2])
    ease = array(head.data.attributes["aw_neck_ease"].data, "value", 1).ravel()

    def warp(p, mask=None):
        return support_field(p, joints, level, lift=lift, influence=mask)

    delta = warp(co)[low, 2] - co[low, 2]
    rest_change(body, rig, warp)
    rest_change(bridge, rig, warp)
    rest_change(head, rig, lambda p: warp(p, ease / 0.76))
    bridge["aw_throat_lift"] = float(np.median(delta))
    return bridge["aw_throat_lift"]
