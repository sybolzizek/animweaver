"""Rebuild a calibrated face into an existing, welded animated head.

The working frame is a robust binocular registration. Evidence is in portrait
millimetres, destination skin in rig units, y toward the occiput, z up.
"""

import numpy as np
from .animated_socket import ramp


def binocular(p, mask):
    points = np.asarray(p)[mask]
    if len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("Missing eye globes")
    halves = [points[points[:, 0] * s > 0] for s in (-1, 1)]
    if not all(map(len, halves)):
        raise ValueError("The globes must straddle the medial axis")
    a, b = [(v.max(0) + v.min(0)) / 2 for v in halves]
    return (a + b) * 0.5, b[0] - a[0]


def camera_arc(lm):
    """Fuse the two halves of a frontal jaw. Parameterize by polar angle."""
    a, b = lm[[468, 473], :2]
    scale = np.linalg.norm(b - a)
    if not np.isfinite(scale) or scale < 1:
        raise ValueError("Missing iris span")
    u = (b - a) / scale
    frame = np.array([u, [-u[1], u[0]]])
    v = (lm[:, :2] - (a + b) / 2) @ frame.T / scale
    chain = [
        234,
        93,
        132,
        58,
        172,
        136,
        150,
        149,
        176,
        148,
        152,
        377,
        400,
        378,
        379,
        365,
        397,
        288,
        361,
        323,
        454,
    ]
    x, y = v[chain].T
    theta = np.arctan2(x, y)
    r = np.hypot(x, y)
    if not np.isfinite(theta).all() or np.any(np.diff(theta) < 0):
        raise ValueError("Occluded chin or crossed landmarks")
    return lambda angle: 0.5 * (
        np.interp(angle, theta, r) + np.interp(-angle, theta, r)
    )


def attach(points, faces, globe_ids, source, calibration, atlas, controls):
    """Fit the independent portrait, section envelope and expression bases.

    The eyelid motion is supplied separately by the fitted lash/globe rig.
    """
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    from .jaw_envelope import _diffuse

    p = np.asarray(points, float)
    center, size = binocular(p, globe_ids)
    mobile = (p - center) / size
    x, y, z = mobile.T
    mask = np.ones(len(p), bool)
    mask[globe_ids] = False
    edges = np.unique(
        np.sort(np.vstack([faces[:, :2], faces[:, 1:], faces[:, [2, 0]]]), axis=1),
        axis=0,
    )
    n = controls["expression"].shape[1]
    if any(len(atlas[key]) < n for key in ("lids", "lips", "brows")):
        raise ValueError("Missing calibrated regions for the expression basis")

    def up(arr):
        return arr[:, [0, 2, 1]] * [1, -1, 1]

    neutral = up(source["vertices"])
    eye, span = binocular(neutral, slice(n, None))
    skin = (neutral[:n] - eye) / span
    fitted = (up(calibration["refit"][:n]) - eye) / span
    ids = calibration["ids"]
    bary = calibration["bary"]
    lm = (skin[ids] * bary[:, :, None]).sum(1)
    # Match coarse orbit and measured lip centres, excluding cut boundaries
    # and separate optics. The large interval spans source subdivision cells.
    region = mask & (y < 0.73) & (z < 0.85) & (z > -1.88)
    live = np.flatnonzero(region)
    d, closest = cKDTree(skin).query(mobile[live], k=12)
    w = np.exp(-d * d / (0.079**2))
    w /= np.maximum(w.sum(1)[:, None], 1e-10)

    def sample(field):
        r = np.zeros((len(p), field.shape[1]))
        r[live] = np.einsum("ij,ijk->ik", w, field[closest])
        return r

    # Register the new cheek planes and nasal depth to the active cut, not
    # the archived neck. Retain the small-scale displacement already sculpted.
    gap, sel = cKDTree(mobile[live]).query(skin)
    surface = mobile[live[sel]]
    shift = fitted - surface
    shift *= np.minimum(1, 0.11 / np.maximum(1e-9, np.linalg.norm(shift, axis=1)))[
        :, None
    ]
    cut = (
        ramp((0.68 - y) / 0.39)
        * ramp((z + 1.875) / 0.166)
        * ramp((0.76 - z) / 0.33)
        * mask
    )
    eye_dist = np.sqrt((abs(x) - 0.5) ** 2 + z * z)
    gate = cut * ramp((eye_dist - 0.23) / 0.22)
    # A side camera constrains the centre ridge. Do not spread a frontal
    # width discrepancy to the bridge or slide vermilion texture on lips.
    match = sample(shift)
    fit = match * gate[:, None] * np.array([0.51, 0.87, 0.66])
    # Estimate the silhouette from angular maxima of the worn mesh above
    # the throat. A symmetric frontal contour removes image yaw bias.
    target = camera_arc(calibration["targets"][0])
    theta = np.arctan2(abs(x), -z)
    radius = np.maximum(0.001, np.hypot(x, z))
    take = mask & (y < 0.46) & (z < 0)
    t = np.linspace(0, 1.55, 102)
    actual = np.array(
        [np.max(radius[take & (abs(theta - a) < 0.02)], initial=0.6) for a in t]
    )
    shift = np.clip(gaussian_filter1d(target(t) - actual, 3), -0.133, 0.10)
    side = ramp((radius - np.interp(theta, t, actual) + 0.44) / 0.42)
    gate = cut * side * ramp((1.46 - theta) / 0.38)
    amount = gate * np.interp(theta, t, shift)
    fit[:, 0] += 0.88 * amount * x / radius
    fit[:, 2] += 0.88 * amount * z / radius
    # Resolve compression under the jaw by propagating to registered skin
    # neighbours only. Preserve the source neck seam and mouth interior.
    free = mask & (y < 0.73) & (z > -1.88) & (z < 0.82)
    fit = _diffuse(fit, edges, free.astype(float), 0.021)
    soft = ramp((radius - 1.07) / 0.36) * ramp((1.28 - theta) / 0.39) * cut
    smooth = _diffuse(mobile + fit, edges, soft, 0.054)
    fit += 0.56 * soft[:, None] * (smooth - mobile - fit)
    fit *= cut[:, None]
    # Recover brow compression with a least-squares fit in the identity's
    # expression basis. Anchor the lid boundary, forehead and nasal root.
    basis = controls["expression"].astype(float)
    bs = basis[:, ids]
    A = (bs * bary[None, :, :, None]).sum(2)[:, :, [0, 2, 1]] * [1, -1, 1]
    goal = np.zeros_like(lm)
    confidence = np.full(len(lm), 0.32)
    brow = np.array(
        [
            55,
            65,
            52,
            53,
            46,
            285,
            295,
            282,
            283,
            276,
            107,
            66,
            105,
            63,
            70,
            336,
            296,
            334,
            293,
            300,
        ]
    )
    outer = np.clip((np.abs(lm[brow, 0]) - 0.18) / 0.68, 0, 1)
    goal[brow, 0] = -np.sign(lm[brow, 0]) * (1 - outer) * 0.031
    goal[brow, 2] = -0.073 + 0.079 * outer
    confidence[brow] = 2.0
    X = (A * confidence[None, :, None]).reshape(len(A), -1)
    weights = np.linalg.solve(
        X @ X.T + np.eye(len(A)) * 0.1, X @ (goal * confidence[:, None]).ravel()
    )
    expression = sample(up(np.einsum("i,ijk->jk", weights, basis)))
    expression *= (cut * ramp((z - 0.049) / 0.108) * ramp((0.70 - z) / 0.29))[:, None]
    mouth_weight = cut * ramp((-0.34 - z) / 0.38)
    smile = sample(up(controls["Smile"][:n]) / span) * mouth_weight[:, None]
    smile *= (0.74 + 0.26 * np.tanh(4 * x))[:, None]
    upper = sample(up(controls["UpperLip"][:n]) / span) * mouth_weight[:, None]
    fields = dict(recast=fit, focus=expression, corner=smile, breath=upper)
    return {name: (field * size).astype("f") for name, field in fields.items()}


def orientation(reference, candidate, triangles):
    def areas(p):
        a, b, c = p[triangles].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    n = areas(reference)
    l = (n * n).sum(1)
    valid = l > np.median(l) * 1e-7
    return (n * areas(candidate)).sum(1)[valid] / l[valid]


def transfer(bank, base, faces):
    """Bound the expression envelope without lowering unaffected controls."""
    rest = base.copy().astype(float)
    for name, d in bank.items():
        best = 1.0
        for _ in range(16):
            ratio = orientation(rest, rest + best * d, faces)
            if np.min(ratio) > 0.18:
                break
            best *= 0.82
        if np.min(ratio) <= 0.18:
            raise ValueError("Degenerate " + name)
        print(
            name,
            "travel",
            float(np.linalg.norm(best * d, axis=1).max()),
            "weight",
            best,
            "orientation",
            ratio.min(),
            flush=True,
        )
        bank[name] = best * d
        if name == "recast":
            rest += bank[name]
    return bank


def acting_schedule(events, times):
    """Smooth interpolant of named acting beats; no dependence on camera fps."""
    frames, values = zip(*events)
    names = ("focus", "corner", "breath", "lid")
    if (
        len(frames) < 2
        or not np.all(np.diff(frames) > 0)
        or not set().union(*values) <= set(names)
    ):
        raise ValueError("Expected ordered facial events")
    out = []
    for time in times:
        j = np.clip(np.searchsorted(frames, time), 1, len(frames) - 1)
        u = ramp((time - frames[j - 1]) / (frames[j] - frames[j - 1]))
        out.append(
            (
                float(time),
                {
                    name: float(
                        np.clip(
                            (1 - u) * values[j - 1].get(name, 0)
                            + u * values[j].get(name, 0),
                            -1,
                            1,
                        )
                    )
                    for name in names
                },
            )
        )
    return out


def perform(
    head, rig, followers, fields, schedule, *, reference_lids=None, bone="DEF-spine.006"
):
    """Attach geometry as additive keys, retaining existing optical hooks and neck weld."""
    from .dressed_detail import array
    from .baked_eyeline import couple_lids

    if head.get("aw_recast"):
        return
    if not head.data.shape_keys:
        head.shape_key_add(name="Basis", from_mix=False)
    original = head.data.shape_keys.key_blocks
    home = array(original[0].data, "co")
    if fields["bind"].shape != home.shape:
        raise ValueError("Resample the new head topology first")
    check = np.linalg.norm(home - fields["bind"], axis=1)
    if np.median(check) > 1.0e-5:
        raise ValueError("Registration mismatch")
    if "Margin response 0" not in original:
        if reference_lids is None:
            raise ValueError("Missing blink response")
        couple_lids(head, rig, bone, followers, reference_lids, [[], []])
        # Blender initializes added relative keys to one in some builds.
        # Empty donor tracks must have no closure of their own.
        for obj in [head, *followers]:
            for side in range(2):
                obj.data.shape_keys.key_blocks[
                    "Margin response " + str(side)
                ].value = 0.0
    for name in ("recast", "focus", "corner", "breath"):
        key = head.shape_key_add(name="Act • " + name, from_mix=False)
        key.data.foreach_set(
            "co", np.ascontiguousarray(home + fields[name], "f").ravel()
        )
        if name == "recast":
            key.value = 1.0
            continue
        key.slider_min = -1.0
        for time, values in schedule:
            key.value = values[name]
            key.keyframe_insert("value", frame=time)
    # Add a directed squint over existing involuntary eyelid motion.
    aperture = float(fields.get("aperture", 0.0))
    for side in range(2):
        for obj in [head, *followers]:
            keys = obj.data.shape_keys.key_blocks
            delta = array(keys["Margin response " + str(side)].data, "co")
            key = obj.shape_key_add(name="Act • eyelid " + str(side), from_mix=False)
            key.data.foreach_set("co", np.ascontiguousarray(delta, "f").ravel())
            key.slider_min = -0.42
            for time, values in schedule:
                closure = values["lid"] * (1 + (-1) ** side * 0.073)
                key.value = float(
                    np.clip(closure - aperture * (1.0 - closure), -0.41, 0.65)
                )
                key.keyframe_insert("value", frame=time)
    head["aw_recast"] = True
    head.data.update()
