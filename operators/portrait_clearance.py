"""Clearance for independently authored oral liners and limbal optical caps."""

import numpy as np
from .animated_socket import ramp
from .dressed_detail import array


def _points(vertices):
    p = np.asarray(vertices, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 4 or not np.isfinite(p).all():
        raise ValueError("Expected finite 3-D liner vertices")
    return p


def seat_cavity(liner, *, clearance=0.105):
    """Keep a stable opening and draw the broad outer rim into the oral volume."""
    if not 0 < clearance <= 0.2:
        raise ValueError("Invalid oral clearance")
    p = _points(liner)
    mid = (p.min(0) + p.max(0)) * 0.5
    d = np.linalg.norm(p - mid, axis=1)
    radius = np.quantile(d, 0.97)
    if not radius > 0:
        raise ValueError("Empty mouth")
    amount = clearance * ramp((d / radius - 0.24) / 0.63)
    return p + (mid - p) * amount[:, None]


def seat_optic(shell, *, recess=0.085):
    """Taper an independently fitted convex corneal shell near its limbus.
    Signed PC normal comes from the dome itself, independent of eye direction.
    """
    p = _points(shell)
    relative = p - p.mean(0)
    _, s, axes = np.linalg.svd(relative, full_matrices=False)
    if not (0 < s[-1] < 0.6 * s[1]):
        raise ValueError("Expected a shallow optical dome")
    axis = axes[-1]
    r = np.linalg.norm(relative @ axes[:2].T, axis=1)
    radius = r.max()
    v = relative @ axis
    central = v[r < 0.28 * radius]
    if not len(central):
        raise ValueError("Optical dome has no central samples")
    f = np.sign(np.median(central) - np.median(v[r > 0.85 * radius]))
    if not f or not 0 < recess < 0.20:
        raise ValueError("Invalid corneal recession")
    d = recess * radius * ramp((r / radius - 0.46) / 0.47)
    return p - d[:, None] * f * axis


def fit(cavity, caps):
    if len(caps) != 2:
        raise ValueError("Expected two optical caps")
    report = {}
    for ob in (cavity, *caps):
        if ob.get("aw_seated"):
            continue
        if ob.data.shape_keys:
            raise ValueError("Expected an attached rigid liner")
        if ob.data.users > 1:
            ob.data = ob.data.copy()
        mesh = ob.data
        linear = np.asarray(ob.matrix_world.to_3x3()).T
        p = array(mesh.vertices, "co") @ linear
        q = seat_cavity(p) if ob == cavity else seat_optic(p)
        report[ob.name] = float(np.max(np.linalg.norm(q - p, axis=1)))
        mesh.vertices.foreach_set(
            "co", np.ascontiguousarray(q @ np.linalg.inv(linear), "f").ravel()
        )
        mesh.update()
        ob["aw_seated"] = True
    return report
