"""Blender adapter: sample nonlinear lid poses from one existing blink slider."""

import numpy as np


def coords(key):
    buf = np.empty(3 * len(key.data), "f")
    key.data.foreach_get("co", buf)
    return buf.reshape(-1, 3)


def follow_weights(obj, rest, *, lashes=False):
    from mathutils.kdtree import KDTree

    tree = KDTree(len(rest))
    for i, p in enumerate(rest):
        tree.insert(p, i)
    tree.balance()
    anchors = []
    for spline in obj.data.splines:
        a = [v.co[:3] for v in spline.points]
        anchors.extend([a[0]] * len(a) if lashes else a)
    rows = [tree.find_n(p, 4) for p in anchors]
    indices = np.array([[i for _, i, _ in row] for row in rows])
    w = np.array([[1 / (1.0e-6 + d * d) for _, _, d in row] for row in rows])
    w /= w.sum(1, keepdims=True)
    return lambda d: (d[indices] * w[..., None]).sum(1)


def setup(obj, source, name, samples):
    """Deltas in object units relative to the neutral fitted skin. Keep existing drivers."""
    keys = obj.data.shape_keys.key_blocks
    base = coords(keys[0])
    if (
        samples.shape[1:] != base.shape
        or len(samples) < 2
        or not np.isfinite(samples).all()
    ):
        raise ValueError("expected at least two finite samples on the same cage")

    def assign(key, delta):
        key.data.foreach_set("co", np.ascontiguousarray(base + delta, "f").ravel())

    neutral = obj.shape_key_add(name=name + " contact", from_mix=False)
    assign(neutral, samples[0])
    neutral.value = 1.0
    linear = samples[-1] - samples[0]
    assign(keys[name], linear)
    count = len(samples) - 1
    for i in range(1, count):
        key = obj.shape_key_add(name=f"{name} arc {i}", from_mix=False)
        assign(key, samples[i] - samples[0] - linear * (i / count))
        driver = key.driver_add("value").driver
        variable = driver.variables.new()
        variable.name = "closure"
        variable.type = "SINGLE_PROP"
        target = variable.targets[0]
        target.id_type = "KEY"
        target.id = source.data.shape_keys
        target.data_path = source.data.shape_keys.key_blocks[name].path_from_id("value")
        driver.expression = f"max(0,1-abs(closure*{count}-{i}))"
