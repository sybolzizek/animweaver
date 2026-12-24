"""Material-space relief for arbitrary skinned cloth and root-locked pile."""

import numpy as np
from .portrait_relief import groove


def array(seq, prop, n=3, dtype="f"):
    a = np.empty((len(seq), n), dtype)
    seq.foreach_get(prop, a.ravel())
    return a


def wrinkles(x, normal, edges, poses, width, depth, ease, seed=0, guard=None):
    """Fit local fold axes to persistent compression; animate amplitude only."""
    if width <= 0 or depth < 0 or not len(poses):
        raise ValueError("invalid scales or poses")
    rng = np.random.default_rng(seed)
    a, b = edges.T
    d = x[b] - x[a]
    length = np.maximum(np.linalg.norm(d, axis=1), 1e-7)
    d /= length[:, None]
    compression = np.array(
        [
            np.clip(1 - np.linalg.norm(p[b] - p[a], axis=1) / length, 0, 0.45)
            for p in poses
        ]
    )
    count = np.maximum(1, np.bincount(edges.ravel(), minlength=len(x)))

    def avg(v):
        return (
            np.bincount(a, v, minlength=len(x)) + np.bincount(b, v, minlength=len(x))
        ) / count

    def diffuse(v):
        for _ in range(5):
            v = avg((v[a] + v[b]) * 0.5)
        return v

    density = np.array([diffuse(avg(c)) for c in compression])
    tensor = np.stack(
        [
            diffuse(avg(compression.mean(0) * d[:, i] * d[:, j]))
            for i in range(3)
            for j in range(3)
        ],
        1,
    ).reshape(-1, 3, 3)
    axis = np.linalg.eigh(tensor)[1][:, :, -1]
    # Spatial buckets keep the number of crease centers independent of tessellation.
    _, ids = np.unique(np.floor(x / (width * 4)), axis=0, return_index=True)
    signal = np.zeros(len(x))
    for k in ids:
        if rng.random() > 0.58:
            continue
        n = normal[k]
        u = axis[k] + rng.normal(0, 0.23, 3)
        if density[:, k].mean() < 0.018:
            u = np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.28, 3)
        u -= n * (n @ u)
        u /= max(np.linalg.norm(u), 1e-6)
        v = np.cross(n, u)
        w = width * rng.uniform(0.65, 1.32)
        delta = x - x[k]
        idx = np.flatnonzero((np.abs(delta).max(1) < 10 * w) & ((normal @ n) > 0.32))
        q = delta[idx]
        t = q @ v / (w * rng.uniform(3.3, 6.8))
        z = (q @ u) / w + rng.uniform(-0.8, 0.8) * t * t
        signal[idx] += (
            groove(z, 0, 1, 0.46)
            * np.exp(-t * t - (q @ n / (w * 2.8)) ** 2)
            * rng.choice([-1.0, 1.0])
        )
    signal = avg((signal[a] + signal[b]) * 0.5)
    signal = np.tanh(signal * 1.65)
    if guard is not None:
        signal *= guard
    response = depth * signal[None, :] * np.clip(ease + 4.8 * density, 0, 1)
    return response


def fit(scene, obj, frames, *, trim=(), additive=False, **settings):
    import bpy
    from mathutils.kdtree import KDTree

    m = obj.data
    if (m.shape_keys and not additive) or m.users != 1:
        raise ValueError("requires independent base mesh")
    x = array(m.vertices, "co")
    n = array(m.vertices, "normal")
    edges = array(m.edges, "vertices", 2, "i")
    poses = []
    start = scene.frame_current
    try:
        for f in frames:
            scene.frame_set(f)
            p = array(
                obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices,
                "co",
            )
            if p.shape != x.shape:
                raise ValueError("topology changed")
            poses.append(p)
    finally:
        scene.frame_set(start)
    guard = None
    if trim:
        tree = KDTree(sum(len(o.data.vertices) for o in trim))
        for o in trim:
            for v in o.data.vertices:
                tree.insert(v.co, 0)
        tree.balance()
        guard = np.clip(
            np.array([tree.find(v)[2] for v in x]) / (settings["width"] * 2), 0, 1
        )
        guard = guard * guard * (3 - 2 * guard)
    h = wrinkles(x, n, edges, poses, guard=guard, **settings)
    if not m.shape_keys:
        obj.shape_key_add(name="Basis")
    for i, f in enumerate(frames):
        key = obj.shape_key_add(name="Compression %d" % f, from_mix=False)
        key.data.foreach_set("co", np.asarray(x + n * h[i, :, None], "f").ravel())
        for j in range(max(0, i - 1), min(len(frames), i + 2)):
            key.value = float(j == i)
            key.keyframe_insert("value", frame=frames[j])
    attr = m.attributes.get("Fold relief") or m.attributes.new("Fold relief", "FLOAT", "POINT")
    attr.data.foreach_set(
        "value", np.float32(0.5 + 0.5 * h.mean(0) / max(settings["depth"], 1e-8))
    )
    scene.frame_set(start)
    return float(abs(h).max())


def pile(obj, scale=0.012, seed=1):
    from .groom_finish import read_uniform

    p, r = read_uniform(obj)
    roots = p[:, 0].copy()
    rng = np.random.default_rng(seed)
    amp = np.sin(roots @ rng.normal(size=(3, 7)) / scale + rng.uniform(0, 6.28, 7))
    drift = amp @ rng.normal(size=(7, 3)) * 0.095
    u = np.linspace(0, 1, p.shape[1])[None, :, None]
    length = np.linalg.norm(p[:, -1] - roots, axis=1)[:, None, None]
    stretch = np.clip(
        1.04 + amp[:, 0] * 0.32 + amp[:, 1] * 0.24 + rng.normal(0, 0.22, len(p)),
        0.58,
        1.95,
    )
    p[:] = (
        roots[:, None]
        + (p - roots[:, None]) * stretch[:, None, None]
        + length * drift[:, None] * u**2
    )
    r *= np.clip(1.2 - u[:, :, 0] ** 2, 0.18, 1.2)
    assert np.array_equal(roots, p[:, 0])
    obj.data.attributes["position"].data.foreach_set("vector", p.ravel())
    obj.data.attributes["radius"].data.foreach_set("value", r.ravel())
    obj.data.update_tag()


def fold_finish(mat, rough_delta=0.2, tint=0.28):
    """Use signed rest relief for ridge/valley weathering and luster."""
    from .look_response import node, source, scale

    t = mat.node_tree
    p = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    attr = node(t, "Attribute")
    attr.attribute_name = "Fold relief"
    fac = attr.outputs["Fac"]
    for name, slope, offset, op in [
        ("Roughness", -rough_delta, rough_delta * 0.5, "ADD"),
        ("Base Color", tint, 1 - tint * 0.5, "MULTIPLY"),
    ]:
        target = p.inputs[name]
        mix = node(t, "MixRGB")
        mix.blend_type = op
        mix.inputs[0].default_value = 1
        t.links.new(source(target), mix.inputs[1])
        t.links.new(scale(t, fac, slope, offset), mix.inputs[2])
        t.links.new(mix.outputs[0], target)
