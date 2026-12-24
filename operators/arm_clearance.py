"""Fit free arms to a moving torso using evaluated triangle patches, without moving the torso."""

import numpy as np
from .section_map import region_weights
from .shoulder_motion import rotation


def angular_envelope(required, *, radius):
    """Smooth upper bound, with no negative lobes or jump at an isolated colliding frame."""
    x = np.asarray(required, float)
    if (
        x.ndim != 1
        or not len(x)
        or not np.isfinite(x).all()
        or (x < 0).any()
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Invalid excursion samples")
    out = x.copy()
    for shift in range(1, min(len(x), int(np.ceil(radius)))):
        weight = 0.5 + 0.5 * np.cos(np.pi * shift / radius)
        np.maximum(out[shift:], weight * x[:-shift], out=out[shift:])
        np.maximum(out[:-shift], weight * x[shift:], out=out[:-shift])
    return out


class SkinPatches:
    """Exclude the blended shoulder seam from both sides of the surface test."""

    def __init__(self, obj):
        import bpy

        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.data
        me.calc_loop_triangles()
        tri = np.array([t.vertices[:] for t in me.loop_triangles])
        self.obj = obj
        self.n = len(me.vertices)
        self.patches = {}
        for tag, prefix in [("body", ("DEF-spine", "DEF-shoulder", "DEF-scapula"))] + [
            (s, tuple("DEF-" + k + "." + s for k in ("upper_arm", "forearm", "hand")))
            for s in "LR"
        ]:
            level = region_weights(obj, ev, prefix, floor=0.1, full=0.9)
            faces = tri[level[tri].min(1) > 0.8]
            if not len(faces):
                raise ValueError("Missing region " + tag)
            ids, indices = np.unique(faces.ravel(), return_inverse=True)
            self.patches[tag] = ids, indices.reshape(-1, 3).tolist()
        for side in "LR":
            if len(np.intersect1d(self.patches[side][0], self.patches["body"][0])):
                raise ValueError("Overlapping skin patches")

    def points(self):
        import bpy

        mesh = self.obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        if len(mesh.vertices) != self.n:
            raise ValueError("Changing vertex count")
        p = np.empty((self.n, 3), "f")
        mesh.vertices.foreach_get("co", p.ravel())
        if not np.isfinite(p).all():
            raise ValueError("Invalid skin position")
        return p

    def tree(self, tag, p, *, padding=0.0):
        from mathutils.bvhtree import BVHTree

        ids, faces = self.patches[tag]
        return BVHTree.FromPolygons(
            p[ids].tolist(), faces, all_triangles=True, epsilon=padding
        )

    def counts(self):
        p = self.points()
        body = self.tree("body", p)
        return [len(body.overlap(self.tree(side, p))) for side in "LR"]


def separate(
    obj,
    rig,
    frames,
    *,
    margin=0.003,
    limit=35.0,
    padding=3.0,
    response=0.32,
    passes=3,
    girdle_travel=0.0,
):
    """Adjust free FK arms on a disposable take before sampling muscles. Angles in degrees.
    Optional girdle_travel is a per-side lateral shoulder translation budget
    in rig units at maximum opening. Use only on unlocked, free shoulders.
    Keep pole, elbow and wrist local rotations. Do not use while hands are planted.
    """
    import bpy
    from .rigify_fit import world_fk
    from .blender_motion import _frames, _linear
    from .contact_audit import render_levels
    from .grip_ik import safe_curl

    scene = bpy.context.scene
    frames = _frames(frames)
    if (
        min(margin, limit, padding, response, girdle_travel) < 0
        or not np.isfinite(girdle_travel)
        or limit <= 0
        or response <= 0
        or passes < 1
        or not (np.diff(frames) == 1).all()
    ):
        raise ValueError("Invalid clearance settings")
    scene.frame_set(frames[0])
    report = []
    with render_levels([obj]):
        patches = SkinPatches(obj)
        pb = rig.pose.bones
        labels = ["upper_arm_fk." + s for s in "LR"]
        cap = np.radians(limit)
        used = np.zeros((len(frames), 2))
        for step in range(passes):
            needed = np.zeros((len(frames), 2))
            axes = np.zeros((len(frames), 2, 3))
            travel = np.zeros_like(axes)
            shoulders = {}
            poses = np.empty((len(frames), 2, 3, 3))
            for t, f in enumerate(frames):
                scene.frame_set(f)
                p = patches.points()
                torso = patches.tree("body", p, padding=margin if not step else 0.0)
                spine = pb["ORG-spine.003"]
                side_axis = np.array(spine.matrix @ spine.bone.matrix_local.inverted())[
                    :3, 0
                ]
                for j, side in enumerate("LR"):
                    if girdle_travel:
                        key = "shoulder." + side
                        bone = pb[key]
                        if any(bone.lock_location) or bone.bone.use_connect:
                            raise ValueError("Shoulder translation unavailable")
                        shoulders[t, j] = (
                            np.array(bone.matrix @ bone.bone.matrix_local.inverted())[
                                :3, :3
                            ],
                            np.array(bone.head - bone.bone.head_local),
                        )
                        travel[t, j] = side_axis * (1 - 2 * j) * girdle_travel
                    arm = pb[labels[j]]
                    pivot = np.array(arm.head)
                    poses[t, j] = np.array(
                        arm.matrix @ arm.bone.matrix_local.inverted()
                    )[:3, :3]
                    axis = np.cross(np.array(arm.tail) - pivot, side_axis * (1 - 2 * j))
                    axes[t, j] = axis / max(1e-9, np.linalg.norm(axis))
                    if not torso.overlap(patches.tree(side, p)):
                        continue
                    if np.linalg.norm(axis) < 1e-7:
                        raise ValueError("Ambiguous opening axis")
                    ids, _ = patches.patches[side]
                    probe = p.copy()

                    def contact(u):
                        R = rotation(axes[t, j], cap * (1 - u))
                        probe[ids] = (
                            (p[ids] - pivot) @ R.T + pivot + travel[t, j] * (1 - u)
                        )
                        return -1.0 if torso.overlap(patches.tree(side, probe)) else 1.0

                    # The rigid patch predicts a correction. Later passes measure actual skinning.
                    if contact(0.0) < 0:
                        needed[t, j] = cap
                    else:
                        needed[t, j] = (
                            1 - safe_curl(contact, subdivisions=1, steps=5)
                        ) * cap
            if not needed.any():
                break
            amount = np.zeros_like(needed)
            for j in range(2):
                base = np.where(
                    needed[:, j] > 0,
                    np.minimum(cap, needed[:, j] + np.radians(padding)),
                    0,
                )
                amount[:, j] = angular_envelope(
                    base, radius=response * scene.render.fps / scene.render.fps_base
                )
            amount = np.minimum(amount, np.maximum(0, cap - used))
            if not amount.any():
                break
            if girdle_travel:
                # Smooth shoulder motion without ever dropping below required clearance.
                for j in range(2):
                    amount[:, j] = smooth_floor(
                        amount[:, j],
                        cap - used[:, j],
                        radius=max(
                            1,
                            round(response * scene.render.fps / scene.render.fps_base),
                        ),
                    )
            used += amount
            prev = {}
            for t, f in enumerate(frames):
                scene.frame_set(f)
                if girdle_travel:
                    world_fk(
                        rig,
                        {
                            "shoulder." + s: shoulders[t, j][0]
                            for j, s in enumerate("LR")
                        },
                        f,
                        prev,
                        {
                            "shoulder." + s: shoulders[t, j][1]
                            + travel[t, j] * amount[t, j] / cap
                            for j, s in enumerate("LR")
                        },
                    )
                world_fk(
                    rig,
                    {
                        label: rotation(axes[t, j], amount[t, j]) @ poses[t, j]
                        for j, label in enumerate(labels)
                    },
                    f,
                    prev,
                )
            _linear(rig.animation_data.action)
            report.append(np.degrees(amount).tolist())
        scene.frame_set(frames[0])
    return report


def audit(obj, rig, frames):
    """Check the finished evaluated action, including the two arms against each other.
    Report arm lengths and actual wrist paths after all FK/skin corrections.
    """
    import bpy
    from .blender_motion import _restore_frame, _frames
    from .contact_audit import render_levels

    scene = bpy.context.scene
    out = []
    frames = _frames(frames)
    with _restore_frame(scene), render_levels([obj]):
        scene.frame_set(frames[0])
        patch = SkinPatches(obj)
        groups = {
            s: [
                rig.pose.bones["DEF-" + k + "." + s]
                for k in ("upper_arm", "forearm", "hand")
            ]
            for s in "LR"
        }
        for f in frames:
            scene.frame_set(f)
            p = patch.points()
            B, L, R = [patch.tree(k, p) for k in ("body", "L", "R")]
            row = {
                "frame": f,
                "left_torso": len(B.overlap(L)),
                "right_torso": len(B.overlap(R)),
                "arms": len(L.overlap(R)),
            }
            for side, bones in groups.items():
                rest = np.array([bone.bone.head_local[:] for bone in bones])
                now = np.array([bone.head[:] for bone in bones])
                error = abs(
                    np.linalg.norm(np.diff(now, axis=0), axis=1)
                    - np.linalg.norm(np.diff(rest, axis=0), axis=1)
                )
                row[side] = {
                    "wrist": now[-1].tolist(),
                    "length_error_mm": float(error.max() * 1000),
                }
            out.append(row)
    return out


def smooth_floor(required, available, *, radius):
    """Diffuse peaks in a constrained 1D signal with clamped ends."""
    floor = np.asarray(required, float)
    ceiling = np.asarray(available, float)
    if (
        floor.ndim != 1
        or not floor.size
        or ceiling.shape != floor.shape
        or not np.isfinite([floor, ceiling]).all()
        or (floor < 0).any()
        or (floor > ceiling).any()
        or radius < 1
    ):
        raise ValueError("Invalid bounds")
    y = floor.copy()
    for _ in range(radius**2):
        pad = np.pad(y, 1, mode="edge")
        y = np.clip((pad[:-2] + 2 * y + pad[2:]) / 4, floor, ceiling)
    return y


def compress_contacts(obj, frames, *, depth=0.014, radius=0.045, response=0.15):
    """Fit contact-driven normal displacement on a fixed, subdivided free-arm take.
    Measure skin intersections after modifiers. Reject new unsafe triangles.
    """
    import bpy
    from mathutils.kdtree import KDTree
    from .contact_audit import render_levels
    from .blender_motion import _restore_frame, _frames
    from .tissue_rig import unsafe_faces

    scene = bpy.context.scene
    frames = _frames(frames)
    if (
        min(radius, depth, response) <= 0
        or not np.isfinite([radius, depth, response]).all()
        or not (np.diff(frames) == 1).all()
    ):
        raise ValueError("Invalid surface response")
    with _restore_frame(scene), render_levels([obj]):
        scene.frame_set(frames[0])
        patch = SkinPatches(obj)
        regions = {
            k: ids[np.asarray(faces)] for k, (ids, faces) in patch.patches.items()
        }

        def surface():
            return obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data

        mesh = surface()
        mesh.calc_loop_triangles()
        tri = np.array([t.vertices[:] for t in mesh.loop_triangles])
        cache = []
        hits = set()

        def contacts(p, collect=False):
            body = patch.tree("body", p)
            count = 0
            for s in "LR":
                pairs = body.overlap(patch.tree(s, p))
                count += len(pairs)
                if collect and pairs:
                    for key, ix in zip(("body", s), np.array(pairs).T):
                        hits.update(regions[key][ix].ravel())
            return count

        for f in frames:
            scene.frame_set(f)
            p = patch.points()
            cache.append((p, contacts(p, True)))
        if not hits:
            return dict(before=0, after=0)
        scene.frame_set(1)
        neutral = patch.points()
        tree = KDTree(len(hits))
        for i in hits:
            tree.insert(neutral[i], int(i))
        tree.balance()
        # The cage is registered in its neutral pose at frame one.
        group = obj.vertex_groups.new(name="Contact relief")
        for v in obj.data.vertices:
            d = tree.find(v.co)[2]
            if d < radius:
                t = min(1.0, (radius - d) / (0.7 * radius))
                group.add([v.index], t * t * (3 - 2 * t), "REPLACE")
        mod = obj.modifiers.new("Contact compression", "DISPLACE")
        mod.vertex_group = group.name
        mod.direction = "NORMAL"
        mod.mid_level = 0.0
        mod.strength = -depth
        rates = np.zeros(len(cache))
        for i, (p, count) in enumerate(cache):
            if not count:
                continue
            scene.frame_set(frames[i])
            delta = patch.points() - p
            best = count
            for k in range(1, 11):
                test = p + delta * (k / 10)
                error = contacts(test)
                if error < best and not unsafe_faces(p, test, tri).any():
                    rates[i] = k / 10
                    best = error
                    if not error:
                        break
        reach = max(1, round(response * scene.render.fps / scene.render.fps_base))
        rates = smooth_floor(rates, np.ones_like(rates), radius=reach)
        before = sum(n > 0 for _, n in cache)
        after = 0
        rejected = 0
        for i, (p, count) in enumerate(cache):
            scene.frame_set(frames[i])
            mod.strength = -depth * rates[i]
            bpy.context.view_layer.update()
            actual = patch.points()
            left = contacts(actual)
            if left > count or unsafe_faces(p, actual, tri).any():
                rates[i] = 0
                left = count
                rejected += 1
            after += int(left > 0)
        for f, v in zip(frames, rates):
            mod.strength = -depth * v
            mod.keyframe_insert("strength", frame=f)
        return dict(
            before=before,
            after=after,
            rejected=rejected,
            peak_mm=1000 * depth * float(max(rates)),
        )
