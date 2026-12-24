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
        p = pts[keep]
        if len(p):
            yield (
                f // 3,
                f % 3,
                p[np.linspace(0, len(p) - 1, min(60, len(p))).astype(int)],
            )


def solve(wrist, joints, pts, nearest, *, clearance=0.00085):
    """Bounded damped point-to-plane fit. Return (axes, pivots, angles, pad distances).

    Positions in metres. Joints ordered thumb to little, four endpoints per digit.
    nearest(p) returns an outward normal and signed distance. Wrist axes are
    longitudinal twist, flexion and deviation. The thumb stays in the palm frame.
    """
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
    groups = []
    for digit, segment, samples in _samples(pts, joints, scale):
        path = [0, 1, 2]
        if digit:
            path += [3 + 2 * (digit - 1)]
            if segment:
                path += [4 + 2 * (digit - 1)]
        groups.append((digit, segment, samples, path))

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
    return np.array(axes), np.array(pivots), best[1], best[2]


def project(scene, rig, hand, target, frames, influence, *, side="L"):
    """Bake overlapping wrist and knuckle corrections from a frozen source take."""
    import bpy
    from mathutils import Matrix
    from mathutils.bvhtree import BVHTree

    frames = list(frames)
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

    def world(obj, dg):
        ob = obj.evaluated_get(dg)
        p = np.empty(len(ob.data.vertices) * 3, "f")
        ob.data.vertices.foreach_get("co", p)
        m = np.asarray(ob.matrix_world)
        return p.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], ob.data

    keys = ["wrist." + side] + [
        f"finger{i}-{j}." + side for i in range(2, 6) for j in (1, 2)
    ]
    saved, angles, stats = [], [], {}
    for k in frames:
        scene.frame_set(k)
        dg = bpy.context.evaluated_depsgraph_get()
        bones = rig.pose.bones

        def pos(bone, tip=False):
            return np.array(rig.matrix_world @ (bone.tail if tip else bone.head))

        w = pos(bones[keys[0]])
        ends = []
        for d in range(1, 6):
            chain = [bones[f"finger{d}-{j}." + side] for j in (1, 2, 3)]
            ends.append([pos(b) for b in chain] + [pos(chain[-1], True)])
        src, _ = world(hand, dg)
        shell, mesh = world(target, dg)
        tree = BVHTree.FromPolygons(shell, [p.vertices[:] for p in mesh.polygons])

        def query(pt):
            v, n, _, dist = tree.find_nearest(pt)
            return n, dist if np.dot(n, pt - v) >= 0 else -dist

        joints = np.array(ends)
        box = src[
            ((src > joints.min((0, 1)) - 0.02) & (src < joints.max((0, 1)) + 0.02)).all(
                -1
            )
        ]
        axes, _, q, gaps = solve(w, joints, box, query)
        angles.append(q)
        stats[k] = {d: round(g * 1000, 1) for d, g in gaps.items()}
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
    for frame, amount, q, (axes, snapshot) in zip(frames, influence, blend, saved):
        # The correction for each child is expressed in its *original* bone
        # frame, so the parent rotation propagates once and only once.
        wrist_delta = np.eye(3)
        for i in range(3):
            wrist_delta = wrist_delta @ _rot(axes[i], q[i] * amount)
        for i, (name, (base, world_q)) in enumerate(zip(keys, snapshot)):
            bone = rig.pose.bones[name]
            m = wrist_delta if i == 0 else _rot(axes[i + 2], q[i + 2] * amount)
            delta = world_q.inverted() @ Matrix(m).to_quaternion() @ world_q
            bone.rotation_quaternion = base @ delta
            bone.keyframe_insert(
                data_path="rotation_quaternion", frame=frame, group=name
            )
    return stats
