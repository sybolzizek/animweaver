"""Cycle render border for isolated edits in a previously rendered, locked shot.

Keep film and lens unchanged. Cover the full changed support and its shadow
guard. Use a full render on intersections with the near plane. Caller must
check reflections, shadows, and the surround of the edit against the prior.
"""

import numpy as np


def window(ndc, width, height, guard=80):
    if guard < 16 or min(width, height) <= 0:
        raise ValueError("Invalid film or guard")
    if len(ndc) == 0 or not np.isfinite(ndc).all():
        raise ValueError("Missing projected support")
    full = [0, 0, width, height]
    if (ndc[:, 3] <= 0).any():
        return full
    xy = ndc[:, :2] / ndc[:, 3:4] * [width / 2, -height / 2] + [width / 2, height / 2]
    lo, hi = xy.min(0), xy.max(0)
    halo = np.maximum(guard, 0.24 * (hi - lo))
    x, y = np.maximum(np.floor(lo - halo), 0).astype(int)
    r, b = np.minimum(np.ceil(hi + halo), [width, height]).astype(int)
    return list(map(int, (x, y, r, b))) if r > x and b > y else full


def set_window(scene, source, indices, guard=80):
    import bpy
    from .dressed_detail import array

    dep = bpy.context.evaluated_depsgraph_get()
    ev = source.evaluated_get(dep)
    cam = scene.camera.evaluated_get(dep)
    cfg = scene.render
    if cfg.resolution_percentage != 100 or cfg.use_motion_blur:
        raise ValueError("Use a native-size, instantaneous exposure")
    w, h = cfg.resolution_x, cfg.resolution_y
    m = np.array(
        cam.calc_matrix_camera(
            dep, x=w, y=h, scale_x=cfg.pixel_aspect_x, scale_y=cfg.pixel_aspect_y
        )
        @ cam.matrix_world.inverted()
        @ ev.matrix_world
    )
    p = array(ev.data.vertices, "co")[indices]
    r = window(p @ m[:, :3].T + m[:, 3], w, h, guard)
    x, y, u, v = r
    cfg.use_border = True
    cfg.use_crop_to_border = False
    # Reset bounds first. Property limits depend on the opposite edge.
    cfg.border_min_x = 0.0
    cfg.border_min_y = 0.0
    cfg.border_max_x = u / w
    cfg.border_max_y = 1 - y / h
    cfg.border_min_x = x / w
    cfg.border_min_y = 1 - v / h
    return r


def combine(original, rendered, rect, *, inset=10, feather=31):
    """Blend only inside the surplus guard band. Neither plate is resampled."""
    if original.shape != rendered.shape or original.dtype != rendered.dtype:
        raise ValueError("Incompatible exposure formats")
    h, w = original.shape[:2]
    x, y, r, b = rect
    if not (0 <= x < r <= w and 0 <= y < b <= h and inset > 0 and feather > 0):
        raise ValueError("Invalid render window")
    u, v = np.arange(x, r), np.arange(y, b)

    def fade(a):
        t = np.clip((a - inset) / feather, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    a = np.ones(len(u))
    z = np.ones(len(v))
    if x > 0:
        a *= fade(u - x)
    if y > 0:
        z *= fade(v - y)
    if r < w:
        a *= fade(r - 1 - u)
    if b < h:
        z *= fade(b - 1 - v)
    gate = z[:, None] * a[None, :]
    out = original.copy()
    ref = original[y:b, x:r].astype("f")
    new = rendered[y:b, x:r].astype("f")
    edge = (gate > 0.1) & (gate < 0.9)
    err = float(np.mean(abs(new[edge] - ref[edge]))) if edge.any() else 0.0
    blend = ref + gate[..., None] * (new - ref)
    if np.issubdtype(out.dtype, np.integer):
        blend = np.rint(blend)
    out[y:b, x:r] = blend
    return out, err
