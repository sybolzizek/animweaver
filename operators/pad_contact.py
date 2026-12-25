"""Grip a moving skin using evaluated pad samples, retaining the captured distal bend."""

import numpy as np


def _axis(x):
    return x / max(1e-10, np.linalg.norm(x))


def _rot(axis, a):
    x, y, z = axis
    s = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * s + (1 - np.cos(a)) * (s @ s)


def _samples(pts, joints, length):
    """Assign surface vertices once, before rotation. Each pad has a pad and a guard."""
    starts = joints[:, :-1].reshape(-1, 3)
    d = np.diff(joints, axis=1).reshape(-1, 3)
    off = pts[:, None] - starts
    along = np.clip((off * d).sum(-1) / (d * d).sum(-1), 0, 1)
    dist = np.linalg.norm(off - d * along[..., None], axis=-1)
    nearest = dist.argmin(axis=1)
    for f in range(len(starts)):
        keep = (nearest == f) & (dist[:, f] < length * 0.123)
        if f % 3 == 2:
            keep &= along[:, f] >= 0.32
        ids = np.flatnonzero(keep)
        if len(ids):
            sample = np.linspace(0, len(ids) - 1, min(60, len(ids))).astype(int)
            yield f // 3, f % 3, ids[sample]


def solve(wrist, joints, pts, nearest, *, clearance=0.00085):
    """Bounded damped point-to-plane fit. Return (axes, pivots, angles, pad distances).

    Positions in metres. Joints ordered thumb to little, four endpoints per digit.
    nearest(p) returns an outward normal and signed distance. Wrist axes are
    longitudinal twist, flexion and deviation. The thumb stays in the palm frame.
    """
    return _fit(wrist, joints, pts, nearest, clearance)[:4]


def _fit(wrist, joints, pts, nearest, clearance=0.00085):
    if joints.shape != (5, 4, 3) or not np.isfinite(joints).all():
        raise ValueError("Expected the five articulated digits")
    ray = joints[2, 0] - wrist
    scale = np.linalg.norm(ray)
    if scale < 1.0e-5:
        raise ValueError("Degenerate palm")
    x = _axis(ray)
    z = _axis(np.cross(x, joints[1, 0] - joints[-1, 0]))
    y = np.cross(z, x)
    axes = [x, y, z]
    pivots = [wrist] * 3
    for points in joints[1:]:
        a, b, c = np.diff(points, axis=0)
        hinge = _axis(np.cross(a, b) + np.cross(b, c))
        axes += [hinge, hinge]
        pivots += list(points[:2])
    cap = np.radians([26, 16, 13] + [24, 14] * 4)
    q = np.zeros(len(cap))
    groups, pads = [], {}
    for digit, segment, ids in _samples(pts, joints, scale):
        if digit and segment == 2:
            pads[digit] = ids
        path = [0, 1, 2]
        if digit:
            path += [3 + 2 * (digit - 1)]
            if segment:
                path += [4 + 2 * (digit - 1)]
        groups.append((digit, segment, pts[ids], path))

    def evaluate(q):
        rotations = [_rot(axis, a) for axis, a in zip(axes, q)]
        rows, gaps, tips = [], [], {}
        for digit, segment, src, path in groups:
            p = src
            for k in reversed(path):
                p = (p - pivots[k]) @ rotations[k].T + pivots[k]
            values = [nearest(point) for point in p]
            i = min(range(len(values)), key=lambda i: values[i][1])
            normal, gap = values[i]
            pad = segment == 2 and digit > 0
            if pad:
                tips[digit] = gap
            if not pad and gap >= 0:
                continue
            row = np.zeros(len(q))
            matrix = np.eye(3)
            tr = np.zeros(3)
            for k in path:
                axis = matrix @ axes[k]
                root = matrix @ pivots[k] + tr
                row[k] = np.dot(normal, np.cross(axis, p[i] - root))
                matrix = matrix @ rotations[k]
                tr = root - matrix @ pivots[k]
            weight = 2.4 if gap < 0 else 1.0
            rows.append(weight * row)
            gaps.append(weight * (gap - (clearance if pad else 0.0)))
        return np.asarray(rows).reshape(-1, len(q)), np.asarray(gaps), tips

    # A weak preference for the original gesture plus a cost on neighbouring
    # knuckle differentials prevents adjacent fingers crossing on a curved target.
    regular = np.diag(0.052 * scale / cap)
    regular = np.vstack([regular, 0.12 * scale * np.diff(np.eye(len(q))[3::2], axis=0)])
    best = None
    for _ in range(12):
        jac, gap, tips = evaluate(q)
        res = np.r_[gap, regular @ q]
        score = res @ res
        if best is None or score < best[0]:
            best = score, q.copy(), tips
        system = np.vstack((jac, regular, np.eye(len(q)) * scale * 0.085))
        step = np.linalg.lstsq(system, -np.r_[res, np.zeros(len(q))], rcond=None)[0]
        new = np.clip(q + 0.66 * np.clip(step, -0.13, 0.13), -cap, cap)
        if np.linalg.norm(new - q) < 1.0e-4:
            break
        q = new
    return np.array(axes), np.array(pivots), best[1], best[2], pads


def project(
    scene,
    rig,
    hand,
    target,
    frames,
    influence,
    *,
    side="L",
    details=False,
    max_penetration_mm=0.1,
):
    """Bake corrections, then measure the same pad vertices on the evaluated skin.

    Returns {frame: {digit: signed gap in mm}}, with 1..4 for index to little
    finger, positive for clearance, negative for penetration. Missing samples
    are omitted. Pass details=True for baseline_mm, candidate_mm (unweighted
    unsmoothed fit), measured_mm, influence and missing digits per frame.
    By default, a pad driven deeper than both max_penetration_mm and
    its baseline triggers a retry at that frame without temporal smoothing,
    then a return to the captured pose if necessary. Details then also include
    smoothed_mm, guarded (triggering digits) and applied_influence. Use
    max_penetration_mm=None to measure without correcting overshoot.
    The hand must preserve its evaluated vertex order through the bake.
    """
    frames = [int(f) if float(f).is_integer() else float(f) for f in frames]
    influence = np.asarray(influence, float)
    if (
        side not in ("L", "R")
        or len(frames) < 3
        or np.any(np.diff(frames) != 1)
        or influence.shape != (len(frames),)
        or not np.isfinite(influence).all()
        or np.any(abs(influence - 0.5) > 0.5)
    ):
        raise ValueError("Expected consecutive frames and bounded grip weights")

    if max_penetration_mm is not None and (
        not np.isfinite(max_penetration_mm) or max_penetration_mm < 0
    ):
        raise ValueError("Expected a finite non-negative penetration limit in mm")
    min_gap = None if max_penetration_mm is None else -max_penetration_mm / 1000
    from .blender_motion import _restore_frame

    with _restore_frame(scene):
        return _project(
            scene, rig, hand, target, frames, influence, side, details, min_gap
        )


def _project(scene, rig, hand, target, frames, influence, side, details, min_gap):
    import bpy
    from mathutils import Matrix
    from .shot_clock import set_source_time
    from .surface_fields import snapshot, surface_tree

    def surfaces(frame):
        set_source_time(scene, frame)
        dg = bpy.context.evaluated_depsgraph_get()
        ob = hand.evaluated_get(dg)
        p = np.empty(len(ob.data.vertices) * 3, "f")
        ob.data.vertices.foreach_get("co", p)
        m = np.asarray(ob.matrix_world)
        tree = surface_tree(*snapshot(target.evaluated_get(dg)))

        def query(pt):
            v, n, _, dist = tree.find_nearest(pt)
            if v is None:
                raise ValueError("No contact surface at frame " + str(frame))
            return n, dist if np.dot(n, pt - v) >= 0 else -dist

        return p.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], query

    def measure(src, query, ids):
        return {d: min(query(p)[1] for p in src[group]) for d, group in ids.items()}

    def mm(gaps):
        return {d: round(g * 1000, 1) for d, g in gaps.items()}

    keys = ["wrist." + side] + [
        f"finger{i}-{j}." + side for i in range(2, 6) for j in (1, 2)
    ]
    saved, angles, probes, stats = [], [], {}, {}
    for k, amount in zip(frames, influence):
        src, query = surfaces(k)
        bones = rig.pose.bones

        def pos(bone, tip=False):
            return np.array(rig.matrix_world @ (bone.tail if tip else bone.head))

        w = pos(bones[keys[0]])
        ends = []
        for d in range(1, 6):
            chain = [bones[f"finger{d}-{j}." + side] for j in (1, 2, 3)]
            ends.append([pos(b) for b in chain] + [pos(chain[-1], True)])
        joints = np.array(ends)
        box = np.flatnonzero(
            ((src > joints.min((0, 1)) - 0.02) & (src < joints.max((0, 1)) + 0.02)).all(
                -1
            )
        )
        axes, _, q, gaps, pads = _fit(w, joints, src[box], query)
        ids = {d: box[idx] for d, idx in pads.items()}
        baseline = measure(src, query, ids) if details or min_gap is not None else {}
        probes[k] = len(src), ids, baseline
        angles.append(q)
        if details:
            stats[k] = dict(
                influence=float(amount),
                baseline_mm=mm(baseline),
                candidate_mm=mm(gaps),
                missing=sorted(set(range(1, 5)) - ids.keys()),
            )
        saved.append(
            (
                axes,
                [
                    (
                        bones[name].rotation_quaternion.copy(),
                        (rig.matrix_world @ bones[name].matrix).to_quaternion(),
                    )
                    for name in keys
                ],
            )
        )
    smooth = np.pad(np.array(angles), ((2, 2), (0, 0)), mode="edge")
    blend = (
        sum(
            weight * smooth[i : i + len(frames)]
            for i, weight in enumerate((1, 4, 6, 4, 1))
        )
        / 16
    )

    def write(index, amount, q):
        frame = frames[index]
        axes, pose = saved[index]
        # The correction for each child is expressed in its *original* bone
        # frame, so the parent rotation propagates once and only once.
        wrist_delta = np.eye(3)
        for i in range(3):
            wrist_delta = wrist_delta @ _rot(axes[i], q[i] * amount)
        for i, (name, (base, world_q)) in enumerate(zip(keys, pose)):
            bone = rig.pose.bones[name]
            m = wrist_delta if i == 0 else _rot(axes[i + 2], q[i + 2] * amount)
            delta = world_q.inverted() @ Matrix(m).to_quaternion() @ world_q
            bone.rotation_quaternion = base @ delta
            bone.keyframe_insert(
                data_path="rotation_quaternion", frame=frame, group=name
            )

    def replay(frame):
        src, query = surfaces(frame)
        count, ids, _ = probes[frame]
        if len(src) != count:
            raise ValueError(f"Evaluated hand topology changed at frame {frame}")
        return measure(src, query, ids)

    def violations(frame, gaps):
        baseline = probes[frame][2]
        return [d for d, g in gaps.items() if g < min(min_gap, baseline[d]) - 1e-7]

    for i, amount in enumerate(influence):
        write(i, amount, blend[i])
    # Re-evaluate only after the full track is written. Smoothing, influence,
    # skinning and other modifiers can all change the solver's predicted gap.
    for i, frame in enumerate(frames):
        gaps = replay(frame)
        if min_gap is not None:
            amount = influence[i]
            smoothed = gaps
            guarded = violations(frame, gaps)
            if guarded and amount:
                write(i, amount, angles[i])
                gaps = replay(frame)
                if violations(frame, gaps):
                    amount = 0.0
                    write(i, amount, angles[i])
                    gaps = replay(frame)
            if details:
                stats[frame].update(
                    smoothed_mm=mm(smoothed),
                    guarded=guarded,
                    applied_influence=float(amount),
                )
        if details:
            stats[frame]["measured_mm"] = mm(gaps)
        else:
            stats[frame] = mm(gaps)
    return stats
