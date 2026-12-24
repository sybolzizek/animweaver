"""Directional surface contact of a posed rigid peripheral against an articulated target.

The advancing axis is measured in world space. Orthogonal ray probes map each
shoe vertex to the nearest incoming surface, even if that vertex is already inside.
"""

import numpy as np


def clearance(tree, points, axis, reach=0.65):
    from mathutils import Vector

    a = Vector(axis).normalized()
    if (
        reach <= 0
        or not np.isfinite(reach)
        or len(a) != 3
        or not np.isfinite(a).all()
        or a.length < 0.99
    ):
        raise ValueError("Expected a nonzero approach and reach")
    offset = reach * a
    best = 2 * reach
    site = None
    for v in points:
        hit, normal, idx, dist = tree.ray_cast(v - offset, a, 2 * reach)
        if idx is not None and dist < best:
            best = dist
            site = tuple(hit)
    return best - reach, site


def probes(scene, frames, tools, targets, axis):
    import bpy
    from .tailoring import collision_surface

    if not targets or not tools or not all(tools.values()):
        raise ValueError("Expected mesh targets and tools")
    initial = scene.frame_current, scene.frame_subframe
    out = []
    try:
        for frame in frames:
            scene.frame_set(int(frame))
            tree = collision_surface(targets)
            graph = bpy.context.evaluated_depsgraph_get()
            samples = {}
            for name, objects in tools.items():
                points = []
                for ob in objects:
                    evaluated = ob.evaluated_get(graph)
                    mat = evaluated.matrix_world
                    points.extend(mat @ v.co for v in evaluated.data.vertices)
                samples[name] = clearance(tree, points, axis)
            out.append(samples)
    finally:
        scene.frame_set(initial[0], subframe=initial[1])
    return out


def distribute(margin, locked, *, cushion=0.003):
    """Distribute approach corrections between whole-body travel and individual chains.

    The first two samples retain incoming velocity. Positive values in margin
    represent free air. On a marked strike, the dominant foot must also close
    any positive gap. Unmarked surfaces may never overrun their limit.
    """
    from scipy.optimize import minimize, LinearConstraint

    m = np.asarray(margin, float)
    lock = np.asarray(locked, bool)
    if (
        m.ndim != 2
        or len(m) < 4
        or m.shape[1] < 1
        or m.shape != lock.shape
        or not np.isfinite(m).all()
        or not np.isfinite(cushion)
    ):
        raise ValueError("Invalid array of signed margins")
    cap = m - cushion
    if np.any(cap[:2] < 0) or lock[:2].any():
        raise ValueError("Need two contact-free samples for the incoming tangent")
    n, w = m.shape
    # Optimise root and net foot offsets. A strictly convex quadratic makes
    # the split unique even for two simultaneous active contacts.
    basis = np.eye(n * (w + 1)).reshape(w + 1, n, -1)
    root = basis[0]
    net = basis[1:].transpose(1, 0, 2)
    relative = net - root[:, None]
    blocks = [
        0.43 * root,
        2.2 * np.diff(root, axis=0),
        7.5 * np.diff(root, 2, axis=0),
        1.65 * relative,
        1.05 * np.diff(relative, axis=0),
        0.6 * np.diff(relative, 2, axis=0),
    ]
    A = np.vstack([z.reshape(-1, basis.shape[-1]) for z in blocks])
    H = A.T @ A
    keep = np.tile(np.arange(n) > 1, w + 1)
    a = net[2:].reshape(-1, basis.shape[-1])[:, keep]
    cap0 = cap[2:].ravel()
    fixed = lock[2:].ravel()
    h = H[keep, :][:, keep]
    constraints = []
    if fixed.any():
        constraints.append(LinearConstraint(a[fixed], cap0[fixed], cap0[fixed]))
    if not fixed.all():
        constraints.append(LinearConstraint(a[~fixed], -np.inf, cap0[~fixed]))
    fit = minimize(
        lambda x: 0.5 * x @ h @ x,
        np.zeros(sum(keep)),
        jac=lambda x: h @ x,
        method="SLSQP",
        constraints=constraints,
        options={"ftol": 1.0e-10, "maxiter": 300},
    )
    if not fit.success:
        raise ValueError(fit.message)
    x = np.zeros(len(keep))
    x[keep] = fit.x
    return root @ x, relative @ x


def seat(take, rest, rows, events, *, actor="A", axis=(1.0, 0.0, 0.0), cushion=0.002):
    """Correct rolling contact on a freely sliding root. Never use on a planted stance."""
    from .body_tasks import origins, local_keys
    from .foreshorten import _world
    from .hand_arc import _skeleton
    from .partner_motion import unit
    from .stance import _reach
    from scipy.spatial.transform import Rotation

    axis = unit(np.asarray(axis, float))
    ticks = np.array([int(k) - 1 for k in rows])
    if (
        len(ticks) < 4
        or not np.isfinite(axis).all()
        or not np.all(np.diff(ticks) == 1)
        or ticks[0] < 0
        or ticks[-1] >= len(take["time"])
        or axis.shape != (3,)
        or np.linalg.norm(axis) < 0.99
    ):
        raise ValueError("Expected consecutive frames and world motion axis")
    gap = np.array([[row[s][0] for s in "LR"] for row in rows.values()])
    lock = np.zeros_like(gap, dtype=bool)
    for e in events:
        (i,) = np.flatnonzero(take["time"][ticks] == e["frame"])
        if e["striker"] not in (actor + ":foot.L", actor + ":foot.R"):
            raise ValueError("Expected a foot on the rolling actor")
        side = e["striker"][-1]
        if list(rows.values())[i][side][1] is None:
            raise ValueError("No surface in the path of the striking shoe")
        lock[i, "LR".index(side)] = True
    retreat, local = distribute(gap, lock, cushion=cushion)
    delta = retreat[:, None] * axis
    b = _skeleton(rest)
    R = _world(take, actor, b, ticks)
    move = take[actor + "_move"][ticks] * rest["scale"] + delta
    at = origins(b, R, move)
    solved = gap - retreat[:, None]
    for i, s in enumerate((".L", ".R")):
        upper, lower, ankle = [x + s for x in ("upperleg01", "lowerleg01", "foot")]
        start, mid, end = at[upper], at[lower], at[ankle]
        line = unit(end - start)
        pole = mid - start - line * np.sum((mid - start) * line, axis=1, keepdims=True)
        dest = end + local[:, i, None] * axis
        lengths = [
            np.linalg.norm(x, axis=-1, keepdims=True) for x in (mid - start, end - mid)
        ]
        m, y, _ = _reach(start, dest, pole, *lengths, flex=(0.02, 2.68))
        solved[:, i] -= (y - end) @ axis
        for joint, u, v in [(upper, mid - start, m - start), (lower, end - mid, y - m)]:
            x, z = unit(u), unit(v)
            q = np.c_[np.cross(x, z), 1 + (x * z).sum(axis=1)]
            R[joint] = Rotation.from_quat(q).as_matrix() @ R[joint]
    keys = local_keys(b, R)
    for name in ("upperleg01", "lowerleg01", "foot"):
        for side in (".L", ".R"):
            channel = take[actor + "_" + name + side]
            q = keys[name + side]
            if channel[ticks[0]] @ q[0] < 0:
                q = -q
            channel[ticks] = q
    for key, value in take.items():
        if key.startswith(actor + ":") and value.ndim == 2 and value.shape[1] == 3:
            value[ticks] += delta
    take[actor + "_move"][ticks] = move / rest["scale"]
    final = origins(b, R, move)
    for side in (".L", ".R"):
        take[actor + ":foot" + side][ticks] = final["foot" + side]
        take[actor + ":knee" + side][ticks] = final["lowerleg01" + side]
    return dict(ticks=ticks, root=retreat, joint=local, after=solved, locks=lock)
