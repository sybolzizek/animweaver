"""Discrete event and contact search over two-handed intercept tasks."""

import numpy as np


def expand(origin, velocity, target, *, radius, length, seed, budget):
    from .choreography import propose

    rng = np.random.default_rng(seed)
    # Stratify direction independently of the sampled evasive motion.
    planes = np.arange(3)
    for i, (r, (lane, end, _)) in enumerate(
        propose(
            origin,
            velocity,
            target,
            radius=radius,
            length=length,
            seed=seed,
            budget=budget,
        )
    ):
        if i % 9 == 0:
            rng.shuffle(planes)
        plane = int(planes[(i // 3) % 3]) - 1
        q = np.array(r["controls"], float)
        t = np.array(r["times"])
        hit = t[8]
        # Search an earlier windup overlapping the avoidance, or a separate beat.
        overlap = rng.random() < 0.5
        width = rng.uniform(0.205, 0.34)
        t[7], t[9] = hit - width, hit + width
        lift = plane * rng.uniform(0.78, 1.09) if plane else rng.uniform(-0.12, 0.12)
        spin = q[8, 8]
        q[6:8, 9] = end * lift * np.array([1, 0.88])
        q[9, 9] = -end * lift * 0.72
        if plane:
            q[7, 8] = spin * 0.68
            q[7, 3] = spin * 0.45
            q[9, 8] = spin * 1.16
            q[6:8, 7] += 0.06
        if overlap:
            q[4:6, 8] = q[6, 8]
            q[4:6, 9] = q[6, 9] * np.array([0.45, 0.86])
            q[4:6, 7] += 0.09
            # Remove the intervening reset.
            t = np.delete(t, 5)
            q = np.delete(q, 5, axis=0)
        else:
            q[5, 9] = 0
        # Pick a support sequence. Preserve the lead plant for a lateral move.
        steps = []
        for j, a, b, xy, yaw in r["steps"]:
            if a > hit and rng.random() < 0.45:
                continue
            if not lane and a < hit and rng.random() < 0.5:
                continue
            steps.append((j, a, b, xy, yaw))
        # Independent axial contact paths, one hand anchored while the other slides.
        grips = np.tile([0.195, -0.195], (len(t), 1))
        anchor = int(rng.integers(3))
        if anchor < 2:
            grips[:, anchor] += (
                (1 - 2 * anchor)
                * rng.uniform(-0.10, 0.115)
                * np.interp(t, [t[2], hit - 0.55, hit, hit + 0.85], [0, 1, 1, 0])
            )
        r.update(
            times=t,
            controls=q,
            steps=steps,
            grip_track=grips,
            attack=rng.uniform(0.77, 1.27),
            brake=rng.uniform(0.8, 1.35),
            lead=rng.uniform(0.035, 0.105),
        )
        yield r, (lane, end, lift)


def signature(a):
    """Classify measured paths, collapsing left/right reflections."""
    k = int(a["contact"]) - 1
    tip = a["tool"] + a["axis"] * a["end"] * a["length"] / 2
    v = tip[min(k + 2, len(tip) - 1)] - tip[max(k - 2, 0)]
    slope = v[2] / max(1e-8, np.linalg.norm(v))
    crossing = np.argmin(abs(a["ball"][:, 1]))
    dz = a["mass_points"][0, 0, 2] - a["mass_points"][crossing, 0, 2]
    return (
        "duck" if dz > 0.255 else "step",
        "rise" if slope > 0.47 else "drop" if slope < -0.47 else "sweep",
    )


def search(
    core, targets, origin, velocity, target, *, budget=27, expression=None, **kwargs
):
    from .choreography import compose

    if expression is not None:
        desired = np.array(expression, float)
        if desired.shape != (3,) or not np.isfinite(desired).all():
            raise ValueError("expected speed, arrival seconds, settling speed")

        def preference(metrics, motion):
            actual = [metrics["speed"], (metrics["frame"] - 1) / 24, metrics["rest"]]
            return -float(np.linalg.norm((actual - desired) / [2, 0.4, 0.2]))

        if "preference" in kwargs:
            raise ValueError("choose expression or preference")
        kwargs["preference"] = preference
    pool, log = compose(
        core,
        targets,
        origin,
        velocity,
        target,
        generator=expand,
        budget=budget,
        count=budget,
        **kwargs,
    )
    groups = {}
    for a in pool:
        key = signature(a)
        row = log[a["candidate"]]
        row.update(
            group="/".join(key),
            plants=int(np.sum(np.diff(a["support_mask"].astype(int), axis=0) > 0)),
            slide=float(np.ptp(a["grip_positions"], axis=0).max()),
        )
        groups.setdefault(key, []).append(a)
    return groups, log


def surface_check(core, targets, take, *, shaft_radius=0.022):
    """Return shaft-body and ball-body gaps, or shaft-hand when no ball is present."""
    import bpy
    from .mh_core import build_core, bake_task, read_core

    _, _, _, weights = read_core(core, targets)
    body = (
        sum(
            w
            for k, w in weights.items()
            if k.startswith(("wrist", "finger", "metacarpal"))
        )
        <= 0.35
    )
    scene = bpy.context.scene
    old = scene.frame_current
    scene.frame_set(1)
    mesh, rig = build_core(core, targets)
    try:
        frames = bake_task(mesh, rig, take)
        dg = bpy.context.evaluated_depsgraph_get()
        distances = []
        for j in range(frames):
            scene.frame_set(j + 1)
            verts = mesh.evaluated_get(dg).data.vertices
            p = np.empty(len(verts) * 3, "f")
            verts.foreach_get("co", p)
            p = p.reshape(-1, 3)
            axis = take["axis"][j]
            half = take["length"] / 2
            u = p[body] - take["tool"][j]
            v = u - np.clip(u @ axis, -half, half)[:, None] * axis
            gaps = [np.linalg.norm(v, axis=1).min() - shaft_radius]
            if "ball" in take:
                gaps.append(
                    np.linalg.norm(p - take["ball"][j], axis=1).min()
                    - take["ball_radius"]
                )
            else:
                hands = p[~body] - take["tool"][j]
                u = hands - np.clip(hands @ axis, -half, half)[:, None] * axis
                gaps.append(np.linalg.norm(u, axis=1).min() - shaft_radius)
            distances.append(gaps)
        return np.min(distances, axis=0).tolist()
    finally:
        for obj in (mesh, rig):
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if not data.users:
                bpy.data.batch_remove(ids=(data,))
        scene.frame_set(old)


def shortlist(rows, load, validate):
    """Lazy expensive validation with fallback within each solved motion group."""
    selected = {}
    for row in sorted(rows, key=lambda x: -x.get("score", 0)):
        if "reject" in row or row["group"] in selected:
            continue
        gaps = validate(load(row))
        row["surface"] = gaps
        if not np.isfinite(gaps).all() or min(gaps) < 0:
            row["reject"] = "surface"
            continue
        selected[row["group"]] = row
    return selected
