"""Balance a registered deltoid and a layered contralateral prosthesis.

Rig bind coordinates, Z up, bilateral reflection across the sagittal plane.
Keep pressure, elbow flex and clavicle animation additive to the revised bind.
"""
import numpy as np
from .arm_profile import _ease, radial_fields


def balance(rest, relief, weights, joints, *, profile_gain, drop, share=0.61):
    """Split stacked muscle relief between skin and shell. Return skin delta
    and a continuous shell displacement callable for both lining and plates.
    drop is measured in rig units on the posed upper-arm heads.
    """
    rest, relief, w, j = map(lambda x: np.asarray(x, float),
                             (rest, relief, weights, joints))
    if (rest.ndim != 2 or rest.shape[1] != 3 or relief.shape != rest.shape
            or w.shape != (len(rest), 2) or j.shape != (3, 3)
            or not all(np.isfinite(v).all() for v in (rest, relief, w, j))
            or not 0 <= share <= 1 or not np.isfinite(drop)
            or not 0 <= profile_gain <= 2):
        raise ValueError("Invalid shoulder registration")
    side = np.sign(j[0, 0])
    axis = j[1] - j[0]
    length = np.linalg.norm(axis)
    ids = np.flatnonzero(w[:, 0] > 0)
    if not side or len(ids) < 32 or length < 1e-7:
        raise ValueError("Missing weighted upper arm")
    # Recover the carrier underneath the earlier radial profile. Both stages
    # of relief were baked into the bind, independently of animated keys.
    base = rest[ids]
    carrier = base
    for _ in range(4):
        profile, _ = radial_fields(carrier, w[ids], j, (side, 0, 0), profile_gain)
        carrier = base - profile
    u = (carrier - j[0]) @ axis / length**2
    cap = _ease((0.49 - u) / 0.25)
    shaft = _ease((0.80 - u) / 0.32)
    change = np.zeros_like(rest)
    # Relieve the atlas cap more than the underlying lateral arm profile.
    change[ids] = -(relief[ids] * (0.20 * shaft + 0.54 * cap)[:, None]
                    + profile * (0.12 * shaft + 0.37 * cap)[:, None])
    mirror = np.array([-1., 1., 1.])
    samples = carrier * mirror
    delta = (relief[ids] + profile) * mirror * share * (0.54 * shaft + 0.46 * cap)[:, None]
    support = _ease((w[ids, 0] - 0.18) / 0.64)
    delta[:, 2] += np.clip(drop, 0., length * 0.065) * cap * support * 0.80
    # The same compact kernel fits all thicknesses, including keyed panels.
    radius = length * 0.167
    valid = (u > -0.53) & (u < 1.0)
    samples, delta = samples[valid], delta[valid]
    if not len(samples):
        raise ValueError("Missing shoulder support")

    def shell(points):
        q = np.asarray(points, float)
        if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
            raise ValueError("Invalid shell")
        result = np.zeros_like(q)
        norms = (samples * samples).sum(1)
        for i in range(0, len(q), 256):
            x = q[i:i+256]
            d2 = norms + (x*x).sum(1)[:, None] - 2 * (x @ samples.T)
            kernel = np.maximum(0., 1 - d2 / radius**2) ** 4
            result[i:i+len(x)] = (kernel @ delta) / np.maximum(
                1., kernel.sum(1, keepdims=True))
        return result

    return change, shell


def _apply(obj, matrix, offset):
    """Transport deltas only. Copy untouched vertices bit for bit."""
    from .dressed_detail import array
    moved = np.any(offset != 0, axis=1)
    if not moved.any():
        return 0.
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    mesh = obj.data
    delta = offset[moved] @ np.asarray(matrix.inverted().to_3x3()).T
    layers = [mesh.vertices]
    if mesh.shape_keys:
        layers.extend(key.data for key in mesh.shape_keys.key_blocks)
    for layer in layers:
        xyz = array(layer, "co")
        xyz[moved] += delta
        layer.foreach_set("co", xyz.ravel())
    mesh.update()
    return float(np.linalg.norm(offset[moved], axis=1).max())


def install(body, rig, panels, cache, *, profile_gain, drop, side="R"):
    """Apply to a bilateral reach rig and its bound hard-surface layers."""
    from .wardrobe_balance import bind_coordinates, transform
    other = {"R": "L", "L": "R"}[side]
    inv = rig.matrix_world.inverted()
    mat = inv @ body.matrix_world
    p = transform(mat, bind_coordinates(body.data))
    rest, relief = cache["rest"], cache["base"]
    if rest.shape != p.shape or not np.allclose(rest + relief, p, atol=1.e-4):
        raise ValueError("Mismatched or already balanced bind mesh")
    joints = np.array([rig.data.bones[side+str(k)].head_local[:] for k in range(3)])
    groups = [body.vertex_groups[k].index for k in (side+"0", side+"1", other+"0")]
    weights = np.zeros((len(p), 3))
    for v in body.data.vertices:
        for g in v.groups:
            if g.group in groups:
                weights[v.index, groups.index(g.group)] = g.weight
    change, shell = balance(rest, relief, weights[:, :2], joints,
                            profile_gain=profile_gain, drop=drop)
    sel = weights[:, 2] > 0
    if not sel.any():
        raise ValueError("Missing receiving upper arm")
    skin_max = float(np.linalg.norm(change, axis=1).max())
    change[sel] += shell(p[sel]) * _ease(weights[sel, 2:3] / 0.25)
    report = {"skin": skin_max, "lining": float(np.linalg.norm(change[sel], axis=1).max())}
    _apply(body, mat, change)
    for obj in panels:
        matrix = inv @ obj.matrix_world
        coords = transform(matrix, bind_coordinates(obj.data))
        report[obj.name] = _apply(obj, matrix, shell(coords))
    return report
