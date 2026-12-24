"""Recover the profile around an upper arm and elbow on existing weighted skin."""

import numpy as np
from .muscle_volume import section_response


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-8)


def _ease(t):
    x = np.clip(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def radial_fields(points, weights, joints, outward, gain=1.0):
    """Neutral contour and flex-only displacement; units inherited from the rig.

    Use the rest bend plane to separate flexor, extensor and lateral surfaces.
    Normalise against local shaft radius, never the distance to the pivot alone.
    """
    p = np.asarray(points, float)
    w = np.asarray(weights, float)
    a, b, c = np.asarray(joints, float)
    side = _unit(np.asarray(outward, float))
    if (
        not np.isfinite(p).all()
        or w.shape != (len(p), 2)
        or min(np.linalg.norm(b - a), np.linalg.norm(c - b)) < 1.0e-7
        or gain < 0
    ):
        raise ValueError("Invalid segment controls")
    neutral, active = np.zeros_like(p), np.zeros_like(p)
    for j, (start, end) in enumerate(((a, b), (b, c))):
        axis = _unit(end - start)
        length = np.linalg.norm(end - start)
        front = _unit(np.cross(np.cross(axis, _unit(c - b if not j else a - b)), axis))
        if j:
            front = -front
        external = _unit(side - axis * (side @ axis))
        t = (p - start) @ axis / length
        ids = np.flatnonzero((w[:, j] > 0.06) & (t > -0.32) & (t < 1.04))
        if len(ids) < 12:
            continue
        u = t[ids]
        cloud = p[ids]
        # Same material-centreline basis used for volumetric skin response.
        _, _, _, line, _ = section_response(
            cloud,
            np.ones((len(ids), 1)),
            np.eye(4)[None, None],
            axis=axis,
            sections=13,
            return_lines=True,
        )
        rad = cloud - start - u[:, None] * (end - start)
        r = np.linalg.norm(rad, axis=1)
        centre = line - start
        centre -= np.outer(centre @ axis, axis)
        # Limit centre bias near the armpit and cut sleeve.
        off = np.column_stack(
            [
                np.interp(u, np.linspace(u.min(), u.max(), len(line)), row)
                for row in centre.T
            ]
        )
        n = _unit(rad - 0.38 * off)
        out = n @ external
        inward = n @ front
        mask = (
            _ease((w[ids, j] - 0.11) / 0.74)
            * _ease((1.02 - u) / 0.19)
            * _ease((u + 0.32) / 0.27)
        )
        mask *= _ease((0.46 - r / length) / 0.19)

        def lobe(t0, width):
            return np.exp(-0.5 * ((u - t0) / width) ** 2)

        if not j:
            cap = lobe(0.10, 0.21) * _ease((out + 0.16) / 0.87)
            biceps = lobe(0.56, 0.145) * _ease((inward + 0.14) / 0.87)
            triceps = lobe(0.455, 0.177) * _ease((0.08 - inward) / 0.81)
            cleft = lobe(0.4, 0.091) * _ease(out / 0.78)
            neutral_gain = (
                0.050 * cap + 0.023 * biceps + 0.026 * triceps - 0.012 * cleft
            )
            flex = 0.040 * biceps - 0.009 * triceps - 0.006 * lobe(0.84, 0.10)
        else:
            extensor = lobe(0.275, 0.19) * _ease((out + 0.28) / 0.95)
            belly = lobe(0.355, 0.16) * _ease((inward + 0.21) / 0.85)
            neutral_gain = 0.026 * extensor + 0.014 * belly - 0.012 * lobe(0.73, 0.14)
            flex = 0.009 * belly + 0.012 * extensor
        neutral[ids] += n * (length * mask * neutral_gain * gain)[:, None]
        active[ids] += n * (length * mask * flex * gain)[:, None]
    return neutral, active


def fit(skin, armature, side, gain=1.0):
    """Modify the neutral surface alone; add the contraction to the live key."""
    from .wardrobe_balance import rest_change, bind_coordinates, transform
    from .dressed_detail import array

    m = armature.matrix_world.inverted() @ skin.matrix_world
    p = transform(m, bind_coordinates(skin.data))
    n = [side + str(i) for i in range(3)]
    ids = {skin.vertex_groups[k].index: i for i, k in enumerate(n[:2])}
    w = np.zeros((len(p), 2))
    for v in skin.data.vertices:
        for g in v.groups:
            if g.group in ids:
                w[v.index, ids[g.group]] = g.weight
    j = np.array([armature.data.bones[k].head_local[:] for k in n])
    neutral, flex = radial_fields(p, w, j, (np.sign(j[0, 0]), 0.0, 0.0), gain)
    rest_change(skin, armature, lambda src: src + neutral)
    keys = skin.data.shape_keys
    channel = keys.key_blocks.get("Elbow compression") if keys else None
    if channel is not None:
        base = array(channel.data, "co")
        base += flex @ np.asarray(m.inverted().to_3x3()).T
        channel.data.foreach_set("co", np.ascontiguousarray(base, "f").ravel())
    skin.data.update()
    return [float(np.linalg.norm(field, axis=1).max()) for field in (neutral, flex)]


def bind_envelope(skin, rig, state, *, channel="Elbow compression"):
    """Apply both registered offsets in rig space, preserving existing key animation."""
    from .wardrobe_balance import rest_change, bind_coordinates, transform
    from .dressed_detail import array

    keys = skin.data.shape_keys
    if not keys or keys.key_blocks.get(channel) is None:
        raise ValueError("Expected a driven contraction channel")
    m = rig.matrix_world.inverted() @ skin.matrix_world
    rest = transform(m, bind_coordinates(skin.data))
    if rest.shape != state["rest"].shape or np.max(abs(rest - state["rest"])) > 1.0e-4:
        raise ValueError("The anatomical cache belongs to a different bind mesh")
    neutral, flex = state["base"], state["flex"]
    if any(x.shape != rest.shape or not np.isfinite(x).all() for x in (neutral, flex)):
        raise ValueError("Invalid muscle changes")
    rest_change(skin, rig, lambda src: src + neutral)
    key = skin.data.shape_keys.key_blocks[channel]
    data = array(key.data, "co")
    data += flex @ np.asarray(m.inverted().to_3x3()).T
    key.data.foreach_set("co", np.ascontiguousarray(data, "f").ravel())
    skin.data.update()
    return [float(np.linalg.norm(d, axis=1).max()) for d in (neutral, flex)]
