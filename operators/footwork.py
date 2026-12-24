"""Foot contact, articulation and support preview. Metres, Z up, horizontal ground."""

from dataclasses import dataclass
import numpy as np
from .stance import _acceleration, contact_hull


def insert_arch(vertices, bones, weights, foot, arch, toes):
    """Insert a midfoot link in fresh mh_core data. Existing toe weights stay intact."""
    toes = tuple(toes)
    if (
        not toes
        or arch in bones
        or arch in weights
        or any(bones[k][0] != foot for k in toes)
    ):
        raise ValueError("Need toe roots parented to foot and an unused arch name")
    start = np.asarray(bones[foot][2], float)
    end = np.mean([bones[k][1] for k in toes], axis=0)
    v = end - start
    if not np.isfinite(v).all() or v @ v < 1.0e-10:
        raise ValueError("Degenerate arch")
    u = np.clip(0.5 + (vertices - start) @ v / (v @ v), 0, 1)
    share = weights[foot] * u * u * (3 - 2 * u)
    weights[foot] = weights[foot] - share
    weights[arch] = share
    bones[arch] = (foot, start, end)
    for k in toes:
        bones[k] = (arch, *bones[k][1:])


def roll(flat, joints, sole, rotations, clearance=0.0):
    """Batched three-link sole. Rest points share one frame; rotations are absolute.
    flat is the nominal ankle (XY and heading from the first rotation), before roll.
    Sole samples correspond to heel, ball and toe. Return ankle and three markers.
    """
    a, j, p, R = map(lambda x: np.asarray(x, float), (flat, joints, sole, rotations))
    n = len(a)
    gap = np.broadcast_to(np.asarray(clearance, float), (n,))
    if (
        a.shape != (n, 3)
        or j.shape != (3, 3)
        or p.shape != (3, 3)
        or R.shape != (n, 3, 3, 3)
        or not all(np.isfinite(x).all() for x in (a, j, p, R, gap))
        or (gap < 0).any()
    ):
        raise ValueError("Invalid foot chain or clearance")
    # Lateral axis defines heading even with heel/toe pitch.
    side = R[:, 0, :2, 0]
    length = np.linalg.norm(side, axis=1, keepdims=True)
    if (length < 1e-7).any():
        raise ValueError("Undefined foot heading")
    side = side / length
    yaw = np.stack((side, side[:, ::-1] * [-1, 1]), 1)
    offsets = np.zeros((n, 3, 3))
    offsets[:, 1:] = np.cumsum(
        (R[:, :2] @ np.diff(j, axis=0)[..., None])[..., 0], axis=1
    )
    rel = offsets + (R @ (p - j)[..., None])[..., 0]
    rows = np.arange(n)
    lowest = rel[:, :, 2].argmin(1)
    v = rel[rows, lowest]
    ankle = a.copy()
    ankle[:, :2] += np.einsum("ni,nij->nj", (p[lowest] - j[0])[:, :2], yaw) - v[:, :2]
    ankle[:, 2] = gap - v[:, 2]
    return ankle, ankle[:, None] + rel


def phases(
    track, fps, *, height=0.05, speed=0.35, blend=0.10, ground=None, minimum=0.10
):
    """Port of contactPhases / holdAt in CodePawl/crucible src/foot-lock.js.
    MIT, Copyright (c) 2026 CodePawl. See Crucible-LICENSE.txt.
    Constant rate supplied by caller, Z-up. Returns contact, targets and fade weights.
    """
    p = np.asarray(track, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or len(p) < 2
        or not np.isfinite(p).all()
        or not np.isfinite([fps, height, speed, blend, minimum]).all()
        or fps <= 0
        or min(height, speed, blend, minimum) < 0
    ):
        raise ValueError("Invalid contact samples or thresholds")
    floor = p[:, 2].min() if ground is None else float(ground)
    if not np.isfinite(floor):
        raise ValueError("Invalid ground height")
    slow = np.linalg.norm(np.gradient(p[:, :2], axis=0), axis=1) * fps <= speed
    candidate = slow & (p[:, 2] - floor <= height)
    on = np.zeros(len(p), bool)
    target = p.copy()
    weight = np.zeros(len(p))
    pad = int(np.ceil(blend * fps))
    for i, j in np.flatnonzero(np.diff(np.r_[False, candidate, False])).reshape(-1, 2):
        if j - i < max(1, int(np.ceil(minimum * fps))):
            continue
        on[i:j] = True
        k = np.arange(max(0, i - pad), min(len(p), j + pad))
        u = np.maximum(
            0,
            1
            - np.maximum.reduce([i - k, k - j + 1, np.zeros_like(k)])
            / max(1, blend * fps),
        )
        w = u * u * (3 - 2 * u)
        win = w > weight[k]
        target[k[win]] = p[i]
        weight[k[win]] = w[win]
    return on, target, weight


@dataclass
class Support:
    active: np.ndarray
    shift: np.ndarray
    hulls: list
    load: np.ndarray
    center: np.ndarray

    def drive(self, feet, forward, smoothing=1.0):
        """Biped transfer and lead signals in foot order; smoothing in samples."""
        from scipy.ndimage import gaussian_filter1d

        p = np.asarray(feet, float)
        axis = np.broadcast_to(np.asarray(forward, float), (len(self.load), 2))
        norm = np.linalg.norm(axis, axis=1, keepdims=True)
        if (
            self.load.shape[1] != 2
            or p.shape != (len(self.load), 2, 3)
            or not np.isfinite(p).all()
            or not np.isfinite(norm).all()
            or (norm < 1.0e-9).any()
            or not np.isfinite(smoothing)
            or smoothing <= 0
        ):
            raise ValueError("Expected two ankle tracks and XY headings")
        lead = ((p[:, 0, :2] - p[:, 1, :2]) * axis / norm).sum(1)
        return gaussian_filter1d(
            [self.load[:, 0] - self.load[:, 1], lead], smoothing, axis=1, mode="nearest"
        )


def support(
    samples,
    fps,
    *,
    radius=0.02,
    com_height=0.9,
    transfer=0.14,
    height=0.004,
    speed=0.13,
    blend=0.065,
    minimum=0.067,
):
    """Detect contacts on T x feet x markers x 3. Return XY foot corrections,
    active hulls, normalized timing weights and an inverted-pendulum COM preview.
    No prescribed stride, cadence, arm swing or character dimensions.
    """
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import eye
    from scipy.sparse.linalg import spsolve

    p = np.asarray(samples, float)
    if (
        p.ndim != 4
        or p.shape[-1] != 3
        or min(p.shape) < 1
        or len(p) < 3
        or not np.isfinite([transfer, com_height]).all()
        or min(transfer, com_height) <= 0
    ):
        raise ValueError("Expected feet and patch markers at each sample")
    n, f, m, _ = p.shape
    r = np.broadcast_to(np.asarray(radius, float), (f, m, 2))
    if not np.isfinite(r).all() or (r <= 0).any():
        raise ValueError("Need positive patch half sizes")
    active = np.zeros((n, f, m), bool)
    weight = np.zeros_like(active, float)
    target = np.empty_like(p)
    for i, k in np.ndindex(f, m):
        active[:, i, k], target[:, i, k], weight[:, i, k] = phases(
            p[:, i, k],
            fps,
            height=height,
            speed=speed,
            blend=blend,
            minimum=minimum,
            ground=0.0,
        )
    stance = active.any(2)
    if not stance.any(1).all():
        raise ValueError(f"No support at sample {np.flatnonzero(~stance.any(1))[0]}")
    # One shared translation per foot. Active markers override incoming/outgoing fades.
    w = np.where(stance[:, :, None], active, weight)
    shift = ((target - p)[:, :, :, :2] * w[..., None]).sum(2) / np.maximum(1, w.sum(2))[
        ..., None
    ]
    xy = p[..., :2] + shift[:, :, None, :]
    corners = r[:, :, None, :] * np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
    hulls = [
        contact_hull((x[mask, None, :] + corners[mask]).reshape(-1, 2))
        for x, mask in zip(xy, active)
    ]
    span = max(1, int(np.ceil(transfer * fps)))
    load = np.stack(
        [
            distance_transform_edt(np.pad(s, span, mode="edge"))[span:-span]
            for s in stance.T
        ],
        1,
    )
    load = np.minimum(span, load)
    load /= load.sum(1, keepdims=True)
    centers = (xy * active[..., None]).sum(2) / np.maximum(1, active.sum(2))[..., None]
    cop = (load[..., None] * centers).sum(1)
    center = spsolve(
        eye(n, format="csc") - com_height / 9.81 * _acceleration(n, fps), cop
    )
    return Support(active, shift, hulls, load, center)


def sole_audit(vertices, regions, active):
    """Check actual sole vertices per contiguous contact. Sliding tracks the same
    low vertices throughout each interval, not the location of successive minima.
    """
    from .body_bind import contact_drift

    p = np.asarray(vertices, float)
    flags = np.asarray(active, bool)
    masks = np.asarray(regions, bool)
    if (
        p.ndim != 3
        or p.shape[2] != 3
        or not np.isfinite(p).all()
        or flags.ndim != 2
        or len(p) != len(flags)
        or masks.shape != (flags.shape[1], p.shape[1])
        or not masks.any(1).all()
        or not flags.any()
    ):
        raise ValueError("Need TxVx3 vertices, patch masks and TxM contacts")
    runs = []
    for j, (mask, signal) in enumerate(zip(masks, flags.T)):
        for a, b in np.flatnonzero(np.diff(np.r_[False, signal, False])).reshape(-1, 2):
            patch = p[a:b, mask]
            drift = contact_drift(patch)
            runs.append(
                dict(
                    marker=j,
                    start=int(a),
                    stop=int(b),
                    slide=max(drift["slide"]),
                    gap=max(0.0, float(patch[:, :, 2].min(1).max())),
                )
            )
    return dict(penetration=max(0.0, -float(p[:, :, 2].min())), runs=runs)


def planted_audit(obj, rig, frames, *, band=0.004):
    """Audit bilateral stance on a shared Z-up carrier. Use persistent sole IDs."""
    import bpy
    from .blender_motion import _restore_frame, _frames
    from .contact_audit import render_levels

    frames = _frames(frames)
    scene = bpy.context.scene
    samples, knees, hips = [], [], []
    pb = rig.pose.bones
    with _restore_frame(scene), render_levels([obj]):
        for f in frames:
            scene.frame_set(f)
            mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            p = np.empty((len(mesh.vertices), 3), "f")
            mesh.vertices.foreach_get("co", p.ravel())
            leg = np.array(
                [
                    [
                        pb["DEF-" + k + "." + s].head[:]
                        for k in ("thigh", "shin", "foot")
                    ]
                    for s in "LR"
                ]
            )
            if not samples:
                ground = float(p[:, 2].min())
                ids = p[:, 2] <= ground + band
                side = np.argmin(
                    np.linalg.norm(p[ids, None, :2] - leg[None, :, 2, :2], axis=-1),
                    axis=1,
                )
            samples.append(p[ids] - [0, 0, ground])
            v = np.diff(leg, axis=1)
            u = v / np.linalg.norm(v, axis=2, keepdims=True)
            knees.append(
                np.degrees(np.arccos(np.clip((u[:, 0] * u[:, 1]).sum(1), -1, 1)))
            )
            hips.append(leg[:, 0].mean(0))
    report = sole_audit(
        samples,
        np.stack([side == j for j in range(2)]),
        np.ones((len(samples), 2), bool),
    )
    return dict(
        report,
        ground=ground,
        knee_max_deg=np.max(knees, 0).tolist(),
        hip_range_m=np.ptp(hips, axis=0).tolist(),
    )


def audit_steps(obj, frames, active, *, band=0.004, rolling=None):
    """Foot patches from frame one. Follow the same vertex IDs through all support windows."""
    import bpy
    from .blender_motion import _restore_frame, _frames
    from .contact_audit import render_levels

    scene = bpy.context.scene
    frames = _frames(frames)
    samples = []
    with _restore_frame(scene), render_levels([obj]):
        for f in frames:
            scene.frame_set(f)
            mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            p = np.empty((len(mesh.vertices), 3), "f")
            mesh.vertices.foreach_get("co", p.ravel())
            if not samples:
                ground = float(p[:, 2].min())
                ids = p[:, 2] <= ground + band
                groups = np.stack([p[ids, 0] * s > 0 for s in [1, -1]])
            samples.append(p[ids] - [0, 0, ground])
    report = sole_audit(samples, groups, active)
    if rolling is not None:
        report.update(rolling_contact(np.array(samples), groups, rolling))
    report["ground"] = ground
    report["swing_height_m"] = [
        float(np.array(samples)[:, m, 2].min(1).max()) for m in groups
    ]
    return report


def rolling_contact(samples, groups, active, band=0.0015):
    """Drift only where the same vertex stays loaded across consecutive frames."""
    active = np.asarray(active, bool)
    drift = []
    height = []
    for i, g in enumerate(groups):
        p = samples[:, g]
        z = p[:, :, 2]
        height.extend(z.min(1)[active[:, i]])
        contact = (z <= z.min(1, keepdims=True) + band) & active[:, i, None]
        drift.extend(
            np.linalg.norm(np.diff(p[:, :, :2], axis=0), axis=2)[
                contact[:-1] & contact[1:]
            ]
        )
    return dict(
        contact_min_m=float(min(height)),
        contact_max_m=float(max(height)),
        patch_step_max_m=float(max(drift)) if drift else None,
    )
