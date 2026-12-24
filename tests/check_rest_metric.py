"""Run in Blender. Measure the response, not the rest key pointer."""

import bpy as b, sys, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.tailoring import Pattern
from operators.sewn_motion import solve

b.ops.wm.read_factory_settings(use_empty=True)
col = b.data.collections.new("empty")
b.context.scene.collection.children.link(col)


def settle(factor, metric):
    pat = Pattern()
    a, z = np.meshgrid(np.linspace(0, 0.1, 9), np.linspace(0.2, 0, 15))
    p = np.stack([a, a * 0, z], axis=-1)
    ids = pat.panel("sample", np.stack([a * factor, z * factor], axis=-1), p)
    w = np.zeros(pat.count)
    w[ids[0]] = 1
    raw, _, _ = solve(
        pat,
        np.tile(p.reshape(1, -1, 3), (26, 1, 1)),
        w,
        col,
        gravity=0.03,
        quality=8,
        metric_limit=metric,
    )
    return np.linalg.norm(np.diff(raw[-1, ids[:, 4]], axis=0), axis=1).sum()


base = settle(1, None)
native = settle(1.2, None)
up = settle(1.2, 0.25)
down = settle(0.85, 0.25)
print("base, native, explicit +20%, explicit -15%", base, native, up, down)
assert 0.225 < up < 0.255 and 0.15 < down < 0.19
