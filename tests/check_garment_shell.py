"""Blender regression. Optional raw garment caches after '-- path/to/cache'."""

from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.garment_support import front_clearance
from operators.shell_contact import shell_clearance
from operators.tailoring import collision_surface
from operators.body_bind import rest_points

theta = np.arange(48) * np.pi / 24
g = np.stack([np.sin(theta), -np.cos(theta), np.zeros_like(theta)], axis=1)[
    None, :, None, :
] + np.array([[0, 0, 0], [0, 0, 0.5], [0, 0, 1]])
strip = np.array([[[[0, 0, 0.2], [0, 0, 0.7]]]])
assert (front_clearance(g, strip)[..., 1] < -1).all()
if "--" in sys.argv:
    path = Path(sys.argv[sys.argv.index("--") + 1])
    outer = np.load(path / "Train.npy")
    lining = [
        np.load(path / f"Lining.{k}.npy").reshape(len(outer), -1, 3) for k in "LR"
    ]
    boots = [
        o
        for c in bpy.data.collections
        if c.name.startswith("Ground | boots")
        for o in c.objects
        if o.type == "MESH" and not o.hide_render
    ]
    deps = bpy.context.evaluated_depsgraph_get()
    samples = [rest_points(o.evaluated_get(deps)) for o in boots]
    out = shell_clearance(outer, [*samples, *lining])
    support = collision_surface(boots)

    def hits(mesh, other):
        ids = np.arange(np.prod(mesh.shape[:2])).reshape(mesh.shape[:2])
        nex = np.roll(ids, -1, 0)
        faces = np.stack(
            [ids[:, :-1], ids[:, 1:], nex[:, 1:], nex[:, :-1]], axis=-1
        ).reshape(-1, 4)
        return len(
            BVHTree.FromPolygons(mesh.reshape(-1, 3).tolist(), faces.tolist()).overlap(
                other
            )
        )

    n = 0
    for f, v in enumerate(out):
        n += hits(v, support)
        for layer in lining:
            ids = np.arange(layer.shape[1]).reshape(49, 72)
            nxt = np.roll(ids, -1, 1)
            faces = np.stack([ids[:-1], nxt[:-1], nxt[1:], ids[1:]], axis=-1).reshape(
                -1, 4
            )
            n += hits(v, BVHTree.FromPolygons(layer[f].tolist(), faces.tolist()))
    print(
        "raw grid residual triangle pairs",
        n,
        "frames",
        len(out),
        "max shift",
        np.linalg.norm(out - outer, axis=-1).max(),
    )
    assert not n
print("shell contact OK")
