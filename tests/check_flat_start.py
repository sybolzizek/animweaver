from pathlib import Path
import bpy as b, sys, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.tailoring import Pattern
from operators.sewn_motion import solve

b.ops.wm.read_factory_settings(use_empty=True)
col = b.data.collections.new("empty")
b.context.scene.collection.children.link(col)
for width, height in [(0.1, 0.24), (0.12, 0.20), (0.09, 0.23)]:
    P = Pattern()
    u, v = np.meshgrid(np.linspace(0, 1, 11), np.linspace(1, 0, 21))
    p = np.stack([u * 0.1, u * 0, v * 0.2], axis=-1)
    ids = P.panel("coupon", np.stack([u * width, v * height], axis=-1), p)
    w = np.zeros(P.count)
    w[ids[0, 5]] = 1
    raw, _, _ = solve(
        P,
        np.tile(p.reshape(1, -1, 3), (30, 1, 1)),
        w,
        col,
        gravity=0.03,
        quality=8,
        flat_start=True,
    )
    q = raw[-1, ids]
    lengths = [
        np.linalg.norm(np.diff(path, axis=0), axis=1).sum() for path in [q[-1], q[:, 5]]
    ]
    print(width, height, lengths)
    assert np.allclose(lengths, [width, height], atol=0.003)
