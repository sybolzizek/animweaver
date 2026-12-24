"""Rest-space two-link IK, pivot contacts and optional point-mass balance on a level floor."""

import numpy as np


def _unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or (length < 1.0e-9).any():
        raise ValueError("Undefined axis or bend plane")
    return x / length


def basis(direction, transverse):
    """Orthonormal columns with first axis on the segment and second near transverse."""
    a = _unit(np.asarray(direction, float))
    c = _unit(np.cross(a, transverse))
    return np.stack(np.broadcast_arrays(a, np.cross(c, a), c), -1)


def _reach(a, b, d, h, k, flex=(0.0, np.pi - 0.0001)):
    if np.minimum(h, k).min() < 1e-8:
        raise ValueError("Zero bone")
    axis = _unit(b - a)
    normal = _unit(np.cross(axis, d))
    near, far = [
        np.sqrt(np.maximum(0, h * h + k * k + 2 * h * k * np.cos(f)))
        for f in flex[::-1]
    ]
    length = np.clip(np.linalg.norm(b - a, axis=-1, keepdims=True), near, far)
    along = (length**2 + h * h - k * k) / (2 * length)
    mid = (
        a
        + axis * along
        + np.cross(normal, axis) * np.sqrt(np.maximum(0, h * h - along**2))
    )
    tip = a + axis * length
    return mid, tip, normal


def hinge(rest, start, end, pole, *, rest_pole, flex=(0.0, np.pi - 0.0001)):
    """Solve a batched two-link chain. Poles are directions. Flex limits in radians.
    Returns middle, reached end, and two absolute rest-to-pose rotations.
    """
    r = np.asarray(rest, float)
    a, b, d = np.broadcast_arrays(*[np.asarray(q, float) for q in (start, end, pole)])
    if (
        r.shape != (3, 3)
        or a.shape[-1:] != (3,)
        or not np.isfinite(r).all()
        or not 0 <= flex[0] <= flex[1] < np.pi
    ):
        raise ValueError("Invalid hinge")
    v = np.diff(r, axis=0)
    h, k = np.linalg.norm(v, axis=1)
    mid, tip, normal = _reach(a, b, d, h, k, flex)
    n0 = _unit(np.cross(r[2] - r[0], rest_pole))
    rotations = [
        basis(vec, normal) @ basis(u, n0).T for vec, u in zip((mid - a, tip - mid), v)
    ]
    return mid, tip, *rotations


def pin_chain(body, poses, chain, targets, influence, *, glides=None):
    """Project an existing bent chain onto world targets. Preserve tip orientation.

    Pass three consecutive active Body bones, including the wrist/ankle. Preserves
    segment twist by parallel transport. Reports reach residuals in scene units.
    """
    from scipy.spatial.transform import Rotation

    q, slides = body.sequence(poses, glides)
    q = q.copy()
    ids = [body.names.index(k) for k in chain]
    a, b, c = ids
    if body.parent[b] != a or body.parent[c] != b:
        raise ValueError("Expected consecutive links and a nonempty Body clip")
    mix = np.broadcast_to(np.asarray(influence, float), (len(q),))
    goal = np.broadcast_to(np.asarray(targets, float), (len(q), 3))
    if (
        not np.isfinite(goal).all()
        or not np.isfinite(mix).all()
        or (mix < 0).any()
        or (mix > 1).any()
    ):
        raise ValueError("Invalid target or influence")
    err = np.zeros(len(q))
    active = mix > 0
    if not active.any():
        return q, err
    M, h = body.forward(q[active], glides={k: v[active] for k, v in slides.items()})
    x, y, z = h[:, a], h[:, b], h[:, c]
    axis = _unit(z - x)
    pole = y - x - axis * np.sum((y - x) * axis, axis=1, keepdims=True)
    dst = z + (goal[active] - z) * mix[active, None]
    mid, end, _ = _reach(
        x,
        dst,
        pole,
        np.linalg.norm(y - x, axis=1, keepdims=True),
        np.linalg.norm(z - y, axis=1, keepdims=True),
    )
    err[active] = np.linalg.norm(end - dst, axis=1)
    for i, old, new in ((a, y - x, mid - x), (b, z - y, end - mid)):
        u, v = _unit(old), _unit(new)
        r = np.column_stack((np.cross(u, v), 1 + (u * v).sum(1)))
        M[:, i] = Rotation.from_quat(r).as_matrix() @ M[:, i]
    for i in ids:
        j = body.parent[i]
        local = M[:, j].transpose(0, 2, 1) @ M[:, i] if j >= 0 else M[:, i]
        q[active, i + 1] = Rotation.from_matrix(local).as_rotvec()
    return q, err


def pivot(ankle, anchor, rotation):
    """Roll a flat foot around a world-space contact, keeping that point stationary."""
    a, p, R = map(lambda x: np.asarray(x, float), (ankle, anchor, rotation))
    if (
        a.shape[-1:] != (3,)
        or p.shape[-1:] != (3,)
        or R.shape[-2:] != (3, 3)
        or not all(np.isfinite(x).all() for x in (a, p, R))
    ):
        raise ValueError("Invalid pivot")
    return p + (R @ (a - p)[..., None])[..., 0]


def contact_hull(*patches):
    """Convex XY hull of active contact patches. Pass None for a lifted foot."""
    from scipy.spatial import ConvexHull, QhullError

    active = [np.asarray(p, float) for p in patches if p is not None]
    if not active or any(
        p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all() for p in active
    ):
        raise ValueError("Need active XY contacts")
    p = np.vstack(active)
    try:
        return p[ConvexHull(p).vertices]
    except QhullError as e:
        raise ValueError("Contact patch has no area") from e


def _acceleration(n, fps):
    """Rest-to-rest second derivative, shared by the preview and force solve."""
    from scipy import sparse as sp

    return (
        sp.diags(
            [np.ones(n - 1), np.r_[-1.0, np.full(n - 2, -2.0), -1.0], np.ones(n - 1)],
            [-1, 0, 1],
            format="csc",
        )
        * fps**2
    )


def _dynamics(points, masses, fps, *, moving_edges=False, allow_flight=False):
    p, m = np.asarray(points, float), np.asarray(masses, float)
    if (
        p.ndim != 3
        or p.shape[2] != 3
        or p.shape[1:2] != m.shape
        or not m.size
        or len(p) < 3
        or (m <= 0).any()
        or not all(np.isfinite(x).all() for x in (p, m, fps))
        or fps <= 0
    ):
        raise ValueError("Need TxNx3 point masses at constant fps")
    n = len(p)
    D = _acceleration(n, fps)
    if moving_edges:
        D = D.tolil()
        D[0, :] = D[1, :]
        D[-1, :] = D[-2, :]
        D = D.tocsc()
    load = ((D @ p.reshape(n, -1)).reshape(p.shape) + [0, 0, 9.81]) * m[None, :, None]
    F = load.sum(1)
    if not allow_flight and (F[:, 2] <= 1.0e-6).any():
        raise ValueError("Unsupported flight or nonpositive ground force")
    cop = (p[:, :, :2] * load[:, :, 2:] - p[:, :, 2:] * load[:, :, :2]).sum(
        1
    ) / np.where(F[:, 2:] > 1.0e-6, F[:, 2:], np.nan)
    return D, load, F, cop


def balance(
    points,
    masses,
    contacts,
    fps,
    *,
    response=1.0,
    margin=0.004,
    friction=0.75,
    smooth=0.012,
    max_shift=0.24,
    temporal=None,
):
    """Solve horizontal corrections over the entire clip. Optional SciPy and OSQP 1.x.
    A point moves by response[i] times the correction. Set planted points to zero.
    Re-evaluate the articulated result with pressure() after re-solving IK.
    """
    import osqp
    from scipy import sparse as sp

    p, m = np.asarray(points, float), np.asarray(masses, float)
    D, load, F, cop = _dynamics(p, m, fps)
    n = len(p)
    w = np.broadcast_to(np.asarray(response, float), m.shape)
    if (
        not np.isfinite(w).all()
        or (w < 0).any()
        or not w.any()
        or len(contacts) != n
        or not np.isfinite([smooth, margin, friction, max_shift]).all()
        or min(smooth, margin) < 0
        or min(friction, max_shift) <= 0
    ):
        raise ValueError("Invalid balance constraints")
    # With fixed heights the centre-of-pressure response is exactly linear in XY.
    Z = (
        sp.diags((load[:, :, 2] @ w) / F[:, 2])
        - sp.diags((p[:, :, 2] @ (w * m)) / F[:, 2]) @ D
    )
    # Apply the same temporal response used when differentiating tracked masses.
    kernel = sp.eye(n) if temporal is None else sp.csr_matrix(temporal)
    if kernel.shape != (n, n) or not np.isfinite(kernel.data).all():
        raise ValueError("Invalid motion filter")
    axes = []
    upper = []
    for patch, origin in zip(contacts, cop):
        hull = contact_hull(patch)
        edge = np.roll(hull, -1, 0) - hull
        out = _unit(edge[:, ::-1] * [1, -1])
        axes.append(sp.csr_matrix(out))
        upper.extend(np.sum(out * (hull - origin), 1) - margin)

    def xy(M):
        return sp.kron(M, sp.eye(2), format="csc")

    # Eight inscribed friction facets constrain the total horizontal reaction.
    angles = np.arange(8) * np.pi / 4
    cone = np.stack([np.cos(angles), np.sin(angles)], 1)
    fac = sp.kron(sp.eye(n), cone)
    A = sp.vstack(
        [
            sp.block_diag(axes) @ xy(Z @ kernel),
            fac @ xy((D @ kernel) * (w @ m)),
            sp.eye(2 * n),
        ],
        format="csc",
    )
    u = np.r_[
        upper,
        (friction * np.cos(np.pi / 8) * F[:, 2:] - F[:, :2] @ cone.T).ravel(),
        np.full(2 * n, max_shift),
    ]
    lo = np.full_like(u, -np.inf)
    lo[-2 * n :] = -max_shift
    H = sp.eye(n) + (smooth**2) * (D.T @ D)
    qp = osqp.OSQP()
    qp.setup(
        P=sp.triu(xy(H), format="csc"),
        q=np.zeros(2 * n),
        A=A,
        l=lo,
        u=u,
        verbose=False,
        eps_abs=1.0e-6,
        eps_rel=1.0e-7,
        max_iter=20000,
        # Fixed update interval keeps the penalty schedule independent of CPU load.
        adaptive_rho_interval=50,
        adaptive_rho_tolerance=1.6,
        polishing=False,
    )
    result = qp.solve(raise_error=False)
    if result.info.status_val != 1:
        raise ValueError("Balance solve: " + result.info.status)
    return result.x.reshape(n, 2)


def pressure(points, masses, contacts, fps):
    """Report ground reaction and signed support margins, no force distribution inferred."""
    _, _, force, cop = _dynamics(points, masses, fps)
    if len(contacts) != len(cop):
        raise ValueError("One support hull per frame")
    margins = []
    for patch, c in zip(contacts, cop):
        h = contact_hull(patch)
        e = np.roll(h, -1, 0) - h
        margins.append(np.min(np.sum(_unit(e[:, ::-1] * [1, -1]) * (h - c), 1)))
    return cop, force, np.asarray(margins)


def balance_fk(evaluate, contacts, fps, *, passes=5, **options):
    """Reproject after each root shift. evaluate(xy) returns points, masses, response.
    Returns cumulative offset and measured (margin, friction demand) per iteration.
    """
    delta = np.zeros((len(contacts), 2))
    history = []
    if passes < 1:
        raise ValueError("Need at least one pass")
    for i in range(passes + 1):
        p, m, response = evaluate(delta.copy())
        _, force, gap = pressure(p, m, contacts, fps)
        demand = np.linalg.norm(force[:, :2], axis=1) / force[:, 2]
        history.append((gap, demand))
        if i == passes or (
            gap.min() >= -1.0e-6 and demand.max() <= options.get("friction", 0.75)
        ):
            break
        delta += balance(p, m, contacts, fps, response=response, **options)
    return delta, history


def planted_pair(chains, shifts, *, flex_limit=135.0, forward=(0, -1, 0)):
    """Constrain requested pelvic translation to both legs' common vertical range.
    chains: left/right x hip/knee/ankle x xyz, in rig metres. Straight legs use forward as the bend direction.
    Preserve lateral and fore/aft intent, reject unreachable horizontal requests.
    """
    legs = np.asarray(chains, float)
    d = np.array(shifts, float, copy=True)
    if (
        legs.shape != (2, 3, 3)
        or d.ndim != 2
        or d.shape[1] != 3
        or not len(d)
        or not np.isfinite(d).all()
        or not np.isfinite(legs).all()
        or not 0 < flex_limit < 180
    ):
        raise ValueError("Invalid stance")
    a, b = np.linalg.norm(np.diff(legs, axis=1), axis=2).T
    offset = legs[:, 0] - legs[:, 2]
    xy2 = ((offset[None, :, :2] + d[:, None, :2]) ** 2).sum(-1)
    upper = (a + b) ** 2 - xy2
    lower = a * a + b * b + 2 * a * b * np.cos(np.radians(flex_limit)) - xy2
    if np.any(upper <= 0):
        raise ValueError("Move feet or reduce horizontal excursion")
    hi = (np.sqrt(upper) - offset[:, 2]).min(1)
    lo = (np.sqrt(np.maximum(lower, 0)) - offset[:, 2]).max(1)
    if np.any(lo > hi):
        raise ValueError("No common hip height")
    d[:, 2] = np.clip(d[:, 2], lo, hi)
    out = {}
    for side, (hip, knee, ankle) in zip("LR", legs):
        axis = _unit(ankle - hip)
        bend = knee - hip
        pole = bend - axis * np.dot(axis, bend)
        if np.linalg.norm(pole) < 1e-6 * np.linalg.norm(ankle - hip):
            hint = np.asarray(forward, float)
            if hint.shape != (3,) or not np.isfinite(hint).all():
                raise ValueError("Invalid bend direction")
            pole = hint - axis * np.dot(axis, hint)
        pole = _unit(pole)
        mid, tip, thigh, shin = hinge(
            [hip, knee, ankle], hip + d, ankle, pole, rest_pole=pole
        )
        if np.max(np.linalg.norm(tip - ankle, axis=-1)) > 1e-6:
            raise ValueError("Foot slipped")
        out[side] = (mid, thigh, shin)
    return d, out


def volume_balance(skin, triangles, fps, *, band=0.004):
    """Estimate double-support margins from a consistently oriented closed carrier.

    Uniform density, point mass at the moving solid centroid, no segment angular
    momentum. Use pressure() with explicit masses when segment data is available.
    Both feet must be fixed and the lowest points must belong to the soles.
    """
    x = np.asarray(skin)
    tri = np.asarray(triangles)
    if (
        x.ndim != 3
        or x.shape[-1] != 3
        or len(x) < 3
        or tri.ndim != 2
        or tri.shape[1] != 3
        or not tri.size
        or tri.dtype.kind not in "iu"
        or tri.min() < 0
        or tri.max() >= x.shape[1]
        or not np.isfinite(x).all()
        or not np.isfinite(band)
        or band <= 0
    ):
        raise ValueError("Invalid support mesh")
    edges = np.concatenate([tri[:, [i, (i + 1) % 3]] for i in range(3)])
    _, index, count = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(count != 2) or np.any(
        np.bincount(index.ravel(), np.sign(edges[:, 1].astype(float) - edges[:, 0]))
    ):
        raise ValueError("Closed oriented surface required")
    origin = x[0].mean(0, dtype=float)
    ground = float(x[0, :, 2].min())
    ids = x[0, :, 2] <= ground + band
    contacts = contact_hull(x[0, ids, :2])
    volumes = []
    centres = []
    for points in x:
        a, b, c = (points - origin)[tri].transpose(1, 0, 2)
        w = np.einsum("ij,ij->i", a, np.cross(b, c))
        total = w.sum()
        if abs(total) < 1e-12 or (volumes and volumes[0] * total <= 0):
            raise ValueError("Invalid enclosed volume")
        volumes.append(total / 6)
        centres.append(origin + np.einsum("i,ij->j", w, a + b + c) / (4 * total))
    centre = np.array(centres) - [0, 0, ground]
    cop, force, margin = pressure(centre[:, None, :], [1.0], [contacts] * len(x), fps)
    return dict(
        centre=centre,
        volume=np.abs(volumes),
        pressure_xy=cop,
        reaction_per_kg=force,
        margin=margin,
    )


def support_shift(skin, triangles, fps, *, response=0.85, band=0.004, **options):
    """Predict XY corrections. Always resample FK and check volume_balance afterwards."""
    state = volume_balance(skin, triangles, fps, band=band)
    base = np.asarray(skin[0])
    area = contact_hull(base[base[:, 2] <= base[:, 2].min() + band, :2])
    return balance(
        state["centre"][:, None, :],
        [1.0],
        [area] * len(skin),
        fps,
        response=response,
        **options,
    )


def replant(rig, frames, correction):
    """Bake an XY correction onto a copy of a translated FK stance with fixed soles."""
    import bpy
    from .blender_motion import _linear, _frames

    frames = _frames(frames)
    scene = bpy.context.scene
    pb = rig.pose.bones
    legs = np.array(
        [
            [pb[k + "_fk." + s].bone.head_local[:] for k in ("thigh", "shin", "foot")]
            for s in "LR"
        ]
    )
    delta = np.asarray(correction, float)
    if delta.shape != (len(frames), 2):
        raise ValueError("One XY offset per frame")
    shifts = []
    torso = pb["torso"]
    for f in frames:
        scene.frame_set(f)
        if not np.allclose(
            np.array((torso.matrix @ torso.bone.matrix_local.inverted()).to_3x3()),
            np.eye(3),
            atol=1e-5,
        ):
            raise ValueError("Needs translation-only pelvis")
        shifts.append((torso.head - torso.bone.head_local)[:])
    offsets, plans = planted_pair(
        legs, np.array(shifts) + np.c_[delta, np.zeros(len(frames))]
    )
    action = rig.animation_data.action
    rig.animation_data.action = action.copy()
    action.use_fake_user = True
    prev = {}
    for i, f in enumerate(frames):
        scene.frame_set(f)
        apply_stance(rig, f, prev, legs, offsets, plans, i)
    _linear(rig.animation_data.action)
    scene.frame_set(frames[0])
    return offsets


def apply_stance(rig, f, prev, legs, shifts, stance, i):
    from .rigify_fit import world_fk

    world_fk(rig, {"torso": np.eye(3)}, f, prev, {"torso": shifts[i]})
    for j, key in enumerate(("thigh", "shin", "foot", "toe")):
        world_fk(
            rig,
            {
                key + "_fk." + s: stance[s][j + 1][i] if j < 2 else np.eye(3)
                for s in "LR"
            },
            f,
            prev,
        )
    for j, s in enumerate("LR"):
        if (
            np.linalg.norm(np.array(rig.pose.bones["DEF-foot." + s].head) - legs[j][2])
            > 1e-4
        ):
            raise ValueError(f"Lost foot lock at {f} on {s}")
