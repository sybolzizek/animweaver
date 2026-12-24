"""Offline inverse dynamics for a registered, closed, metre-scale FK carrier."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter1d
from .stance import _dynamics

LIMBS = (
    ("upperleg01", "lowerleg01", "foot", "toe"),
    ("upperarm01", "lowerarm01", "hand"),
)


def inertia(p, tri, joints, names, *, density=1000.0, spacing=0.011):
    """Integrate vertical chords using two Gauss points and collapse each region
    to a six-point quadrature preserving first and second moments."""
    if not np.isfinite([spacing, density]).all() or min(density, spacing) <= 0:
        raise ValueError("Invalid units")
    a, b, c = p[tri].transpose(1, 0, 2)
    volume = abs(np.einsum("ij,ij->", a, np.cross(b, c))) / 6
    if volume <= 1e-9:
        raise ValueError("Zero volume")
    # Scan along Y. Pair successive hits per XZ ray, independent of winding.
    m = p[:, [0, 2]]
    origin = m.min(0) - spacing * 0.371
    q = (m - origin) / spacing
    cols = int(q[:, 0].max() + 2)
    grid = q[tri]
    start = np.ceil(grid.min(1)).astype(int)
    size = np.maximum(0, np.floor(grid.max(1)).astype(int) - start + 1)
    counts = size.prod(1)
    ids = np.repeat(np.arange(len(tri)), counts)
    k = np.arange(len(ids)) - np.repeat(counts.cumsum() - counts, counts)
    uv = start[ids] + np.c_[k % size[ids, 0], k // size[ids, 0]]
    a, b, c = grid[ids].transpose(1, 0, 2)

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    det = cross(b - a, c - a)
    det[abs(det) < 1.0e-12] = np.nan
    u = cross(uv - a, c - a) / det
    v = cross(b - a, uv - a) / det
    ok = (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12)
    depths = (p[tri[ids], 1] * np.c_[1 - u - v, u, v]).sum(1)[ok]
    rays = uv[ok] @ [1, cols]
    ix = np.lexsort((depths, rays))
    # Neighbour faces can contribute the same hit along a shared edge.
    if not len(ix):
        raise ValueError("No rays hit the carrier, reduce spacing")
    ix = ix[np.r_[True, (np.diff(rays[ix]) != 0) | (abs(np.diff(depths[ix])) > 1e-9)]]
    if len(ix) % 2 or not np.array_equal(rays[ix[::2]], rays[ix[1::2]]):
        raise ValueError("Odd ray crossings, inspect closed carrier")
    low, high = depths[ix].reshape(-1, 2).T
    x, z = (origin + spacing * uv[ok][ix[::2]]).T
    mid = (low + high) / 2
    half = (high - low) / 2
    cloud = np.vstack([np.c_[x, mid + s * half / np.sqrt(3), z] for s in (-1, 1)])
    weight = np.tile(half, 2)
    weight *= volume * density / weight.sum()
    segments = joints.copy()
    for side in "LR":
        for chain in LIMBS:
            for prev, nxt in zip(chain, chain[1:]):
                segments[names.index(prev + "." + side), 1] = segments[
                    names.index(nxt + "." + side), 0
                ]
    samples = np.linspace(segments[:, 0], segments[:, 1], 25, axis=1)
    labels = cKDTree(samples.reshape(-1, 3)).query(cloud)[1] // 25
    pts = []
    masses = []
    idx = []
    for j in np.unique(labels):
        mask = labels == j
        w = weight[mask]
        if w.sum() <= 0:
            continue
        center = np.average(cloud[mask], axis=0, weights=w)
        r = cloud[mask] - center
        val, axis = np.linalg.eigh((r.T * w) @ r / w.sum())
        d = np.sqrt(np.maximum(0, 3 * val))[:, None] * axis.T
        pts.extend(center + np.vstack([d, -d]))
        masses.extend([w.sum() / 6] * 6)
        idx.extend([j] * 6)
    return np.array(pts), np.array(masses), np.array(idx)


def reaction(points, load, patches, owners, *, friction=0.78):
    """Fit force and moment using unilateral, inscribed polyhedral friction cones.
    Return world forces per foot, moments about the unweighted sample centroid and unresolved wrench."""
    center = points.mean(0)
    target = np.r_[load.sum(0), np.cross(points - center, load).sum(0)]
    if not len(patches):
        return np.zeros((2, 6)), center, target
    phases = np.arange(8) * np.pi / 4
    rays = np.c_[friction * np.cos(phases), friction * np.sin(phases), np.ones(8)]
    forces = np.tile(rays, (len(patches), 1))
    moments = np.cross(np.repeat(patches - center, len(rays), axis=0), forces)
    A = np.column_stack([forces, moments]).T
    coeff, _ = nnls(
        np.vstack([A, 0.003 * np.eye(len(forces))]),
        np.r_[target, np.zeros(len(forces))],
        maxiter=10 * len(forces),
    )
    byfoot = np.zeros((2, 6))
    np.add.at(byfoot, np.repeat(owners, len(rays)), A.T * coeff[:, None])
    return byfoot, center, target - byfoot.sum(0)


def soles(x, active, band=0.004, *, reference=None):
    """Select actual low vertices separately per foot at each contact."""
    reference = x[0] if reference is None else reference
    near = reference[:, 2] < reference[:, 2].min() + 0.048
    regions = [near & (reference[:, 0] * s > 0) for s in [1, -1]]
    phi = np.arange(10) * np.pi / 5
    axes = np.array([np.sin(phi), np.cos(phi)])
    for pose, flags in zip(x, active):
        patches = []
        owners = []
        for side in np.flatnonzero(flags):
            p = pose[regions[side]]
            p = p[p[:, 2] < p[:, 2].min() + band]
            patch = p[np.unique(np.argmax(p[:, :2] @ axes, axis=0))].copy()
            patch[:, 2] = 0
            patches.extend(patch)
            owners.extend([side] * len(patch))
        yield np.array(patches), owners


def inertial_loads(xyz, mass, fps, *, moving_edges=False, allow_flight=False):
    """Extrapolate velocity at open clip edges before filtering and differentiating."""
    if len(xyz) < 3:
        raise ValueError("Need at least three frames")
    sigma = 0.039 * fps
    padding = 0
    if moving_edges:
        padding = int(np.ceil(4 * sigma)) + 2
        t = np.arange(1, padding + 1)[:, None, None]
        xyz = np.concatenate(
            [
                xyz[0] + t[::-1] * (xyz[0] - xyz[1]),
                xyz,
                xyz[-1] + t * (xyz[-1] - xyz[-2]),
            ]
        )
    smooth = gaussian_filter1d(xyz, sigma, axis=0, mode="nearest")
    if padding:
        smooth = smooth[padding:-padding]
    _, load, force, _ = _dynamics(
        smooth, mass, fps, moving_edges=moving_edges, allow_flight=allow_flight
    )
    return smooth, load, force


def evaluate(
    a,
    active,
    *,
    density=1000.0,
    friction=0.78,
    mass_model=None,
    reference=None,
    moving_edges=False,
    allow_flight=False,
):
    names = list(a["names"])
    skin = a["skin"].astype(float)
    joints = a["joints"]
    if mass_model is None:
        mass_model = inertia(skin[0], a["tri"], joints[0], names, density=density)
    rest, mass, owner = mass_model
    mats = a["transforms"][:, owner]
    u, _, vh = np.linalg.svd(mats[:, :, :3, :3])
    xyz = np.einsum("tnij,nj->tni", u @ vh, rest) + mats[:, :, :3, 3]
    fps = float(a["fps"])
    if np.shape(active) != (len(xyz), 2) or (
        not allow_flight and not np.all(np.any(active, axis=1))
    ):
        raise ValueError("No flight support")
    # Suppress sampling noise before differentiating the moving inertia points.
    smooth, load, force = inertial_loads(
        xyz, mass, fps, moving_edges=moving_edges, allow_flight=allow_flight
    )
    patches = list(soles(skin, active, reference=reference))
    foot, centers, resid = map(
        np.stack,
        zip(
            *(
                reaction(p, loads, h, s, friction=friction)
                for p, loads, (h, s) in zip(smooth, load, patches)
            )
        ),
    )
    torque = {}
    effort = {}
    drive = {}
    for j, side in enumerate("LR"):
        for chain in LIMBS:
            for k, key in enumerate(chain[:-1]):
                label = key + "." + side
                joint = names.index(label)
                mask = np.isin(owner, [names.index(t + "." + side) for t in chain[k:]])
                pos = joints[:, joint, 0]
                moment = np.cross(smooth[:, mask] - pos[:, None], load[:, mask]).sum(1)
                if chain == LIMBS[0]:
                    moment -= foot[:, j, 3:] + np.cross(centers - pos, foot[:, j, :3])
                torque[label] = moment
                axis = a["transforms"][:, joint, :3, 0].copy()
                axis /= np.linalg.norm(axis, axis=1, keepdims=True)
                sagittal = np.sum(moment * axis, axis=1)
                for group, sign, arm, limit in ACTUATORS[key]:
                    tag = group + "." + side
                    effort[tag] = np.maximum(sign * sagittal, 0) / arm
                    drive[tag] = np.clip(
                        gaussian_filter1d(effort[tag] / limit, 0.05 * fps), 0, 1
                    )
    return dict(
        foot=foot,
        center=np.average(xyz, axis=1, weights=mass),
        residual=resid,
        total=mass.sum(),
        force=force,
        torque=torque,
        effort=effort,
        drive=drive,
        points=smooth,
        mass=mass,
        owners=owner,
        patches=patches,
        mass_model=mass_model,
    )


# Editable animation priors. Aggregate movers, lever arms (m) and output scales (N).
ACTUATORS = {
    "upperleg01": (
        ("gluteus maximus", 1, 0.052, 3100),
        ("rectus femoris", -1, 0.04, 2200),
    ),
    "lowerleg01": (("vastus", -1, 0.042, 3400), ("biceps femoris", 1, 0.035, 2200)),
    "foot": (("gastrocnemius", 1, 0.05, 2700), ("tibialis anterior", -1, 0.031, 1050)),
    "upperarm01": (("latissimus dorsi", 1, 0.04, 1500), ("deltoid", -1, 0.032, 1400)),
    "lowerarm01": (
        ("triceps brachii", 1, 0.025, 1350),
        ("biceps brachii", -1, 0.035, 1150),
    ),
}


def timing(result, fps):
    """One time warp for the full rig. Overloaded beats take longer at shared capacity."""
    demand = np.max(np.stack(list(result["drive"].values())), axis=0)
    impulse = np.linalg.norm(
        np.diff(result["force"], axis=0, prepend=result["force"][:1]), axis=1
    )
    rate = (
        1 + 0.34 * np.maximum(0, demand - 0.43) + 0.12 * np.minimum(1, impulse / 140.0)
    )
    rate = gaussian_filter1d(rate, 0.112 * fps)
    t = np.r_[0, np.cumsum(0.5 * (rate[1:] + rate[:-1]))]
    return np.interp(np.linspace(0, t[-1], round(t[-1]) + 1), t, np.arange(len(t)))


def rock(a, active, result, side, t):
    """Roll over the heel and metatarsals. Use a hinged toe where the rig lacks an arch."""
    from .footwork import roll
    from .shoulder_motion import rotation
    from scipy.interpolate import PchipInterpolator

    names = list(a["names"])
    s = "LR"[side]
    ankle, ball = a["rest"][side, 2:]
    x = a["skin"][0]
    sole = x[(x[:, 2] < x[:, 2].min() + 0.025) & (x[:, 0] * (1 - 2 * side) > 0)]
    mid = (ankle + ball) / 2
    samples = []
    for mask in [
        sole[:, 1] > mid[1],
        (sole[:, 1] <= mid[1]) & (sole[:, 1] >= ball[1]),
        sole[:, 1] < ball[1],
    ]:
        sub = sole[mask]
        samples.append(sub[sub[:, 2].argmin()].copy())
    markers = np.stack(samples)
    markers[:, 2] = 0
    channel = names.index("foot." + s)
    orig = a["joints"][:, channel, 0]
    yaw = np.unwrap(
        np.arctan2(a["transforms"][:, channel, 1, 0], a["transforms"][:, channel, 0, 0])
    )

    def at(x):
        return PchipInterpolator(np.arange(len(orig)), x)(t)

    turn = rotation([0, 0, 1], at(yaw))
    flat = at(orig)
    pitch = np.zeros(len(t))
    toe = np.zeros_like(pitch)
    push = result["drive"]["gastrocnemius." + s]
    load = result["foot"][:, side, 2] / (result["total"] * 9.81)
    grounded = np.ones(len(t), bool)
    segments = np.flatnonzero(np.diff(np.r_[False, ~active[:, side], False])).reshape(
        -1, 2
    )
    for start, end in segments:
        i = start - 1
        if i < 0 or end >= len(orig):
            raise ValueError("Need grounded boundary poses")
        grounded[(t > i) & (t < end)] = False
        span = end - i
        pre = min(4, i)
        post = min(3, len(orig) - 1 - end)
        if min(pre, post) < 1:
            raise ValueError("Need roll windows")
        strength = np.max(push[i - pre : i + 1])
        amp = 14 + 14 * strength
        heel = -6 - 6 * np.clip(max(load[end : end + post + 1]), 0, 1)
        times = [i - pre, i, i + 0.23 * span, i + 0.67 * span, end, end + post]
        u = np.clip(t, times[0], times[-1])
        pitch += PchipInterpolator(times, [0, amp, amp * 0.70, heel * 0.65, heel, 0])(u)
        toe += PchipInterpolator(times, [0, 0, amp * 0.5, heel * 0.65, heel, 0])(u)
    footR = turn @ rotation([1, 0, 0], np.radians(pitch))
    toeR = turn @ rotation([1, 0, 0], np.radians(toe))
    clearance = np.maximum(0, flat[:, 2] - ankle[2])
    target, _ = roll(
        flat,
        [ankle, mid, ball],
        markers,
        np.stack([footR, footR, toeR], axis=1),
        clearance,
    )
    # Use the actual underside, not just three proxy points, for vertical placement.
    rel = (footR @ (sole - ankle).T).transpose(0, 2, 1)
    tip = sole[:, 1] < ball[1]
    rel[:, tip] = (footR @ (ball - ankle))[:, None, :] + (
        toeR @ (sole[tip] - ball).T
    ).transpose(0, 2, 1)
    target[:, 2] = clearance - rel[:, :, 2].min(1)
    return target, footR, toeR, turn, grounded, pitch


def plan(a, source, result, t):
    from .shoulder_motion import rotation
    from .paired_motion import plant_height
    from scipy.interpolate import PchipInterpolator
    from .soft_motion import lag
    from .stance import balance

    fps = float(a["fps"])

    def at(x):
        return PchipInterpolator(np.arange(len(x)), x)(t)

    root = at(
        a["joints"][
            :, [list(a["names"]).index("upperleg01." + s) for s in "LR"], 0
        ].mean(1)
    )
    R = rotation([0, 0, 1], at(source["yaw"]))
    legs = a["rest"][:, :3]
    hip = legs[:, 0].mean(0)
    rel = (legs[:, 0] - hip) @ R.transpose(0, 2, 1)
    feet, footR, toeR, turn, active, pitch = [
        np.stack(v, axis=1)
        for v in zip(*(rock(a, source["active"], result, j, t) for j in range(2)))
    ]
    # Carry inertial demand from limbs and torso into the pelvis/support projection.
    response = np.array(
        [
            0
            if str(a["names"][i]).startswith(("foot", "toe"))
            else 0.48
            if str(a["names"][i]).startswith("lowerleg")
            else 1
            for i in result["owners"]
        ]
    )
    xy = balance(
        result["points"],
        result["mass"],
        [p[:, :2] for p, _ in result["patches"]],
        fps,
        response=response,
        margin=0.008,
    )
    root[:, :2] += at(xy)
    axial = at(result["force"][:, 2]) - result["total"] * 9.81
    root[:, 2] -= lag(np.clip(axial / 23000, -0.009, 0.018), fps=fps, frequency=5.0)
    lengths = np.linalg.norm(np.diff(legs, axis=1), axis=-1).sum(1)
    for i, x in enumerate(root):
        x[2] = plant_height(x, rel[i], feet[i], lengths)
    return dict(
        root=root,
        hip=hip,
        rotation=R,
        feet=feet,
        turn=turn,
        footR=footR,
        toeR=toeR,
        active=active,
        pitch=pitch,
        time=t,
    )


def refine(a, plan, result):
    """Close the pelvis loop on rolling support, retaining the retimed arm take."""
    from .stance import balance_fk
    from .stride import _controls
    from .paired_motion import plant_height

    fps = float(a["fps"])
    names = list(a["names"])
    ids = result["owners"]
    patches = [p[:, :2] for p, _ in result["patches"]]
    legs = a["rest"][:, :3]
    offsets = (legs[:, 0] - plan["hip"]) @ plan["rotation"].transpose(0, 2, 1)
    lengths = np.linalg.norm(np.diff(legs, axis=1), axis=-1).sum(1)
    base = _controls(legs, plan["root"], offsets, plan["feet"], plan["turn"])
    rest, mass, _ = result["mass_model"]
    mat = a["transforms"][:, ids]
    u, _, v = np.linalg.svd(mat[:, :, :3, :3])
    original = np.einsum("tnij,nj->tni", u @ v, rest) + mat[:, :, :3, 3]
    w = np.array(
        [
            0
            if names[i].startswith(("toe", "foot"))
            else 0.35
            if names[i].startswith("lowerleg")
            else 0.85
            if names[i].startswith("upperleg")
            else 1
            for i in ids
        ]
    )
    kernel = gaussian_filter1d(np.eye(len(mat)), 0.039 * fps, axis=0, mode="nearest")
    roots = []

    def update(xy):
        root = plan["root"].copy()
        root[:, :2] += xy
        for i, x in enumerate(root):
            x[2] = plant_height(x, offsets[i], plan["feet"][i], lengths)
        roots.append(root)
        ctrl = _controls(legs, root, offsets, plan["feet"], plan["turn"])
        out = original + (root - plan["root"])[:, None, :]
        for j, s in enumerate("LR"):
            for k, bone in enumerate(LIMBS[0]):
                mask = ids == names.index(bone + "." + s)
                if k >= 2:
                    out[:, mask] = original[:, mask]
                    continue
                rot = ctrl[s][k] @ base[s][k].transpose(0, 2, 1)
                old = plan["root"] + offsets[:, j] if not k else plan["feet"][:, j]
                new = root + offsets[:, j] if not k else old
                out[:, mask] = new[:, None] + (
                    original[:, mask] - old[:, None]
                ) @ rot.transpose(0, 2, 1)
        return (kernel @ out.reshape(len(out), -1)).reshape(out.shape), mass, w

    _, history = balance_fk(
        update, patches, fps, temporal=kernel, margin=0.009, smooth=0.008, passes=4
    )
    best = max(range(len(history)), key=lambda i: history[i][0].min())
    return roots[best], [float(gap.min()) for gap, _ in history]
