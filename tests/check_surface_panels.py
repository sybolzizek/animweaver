import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.surface_panels import panels

u = np.linspace(-1, 1, 23)


def flat(a, b, h):
    return np.c_[a, b, h]


parts = list(
    panels(
        u,
        u,
        flat,
        thickness=0.1,
        trim=lambda x, y: abs(x) - 0.31,
        relief=lambda x, y: 0.05 * y,
    )
)
assert len(parts) == 2
for p, f, g, uv in parts:
    a, b, c = p[f].transpose(1, 0, 2)
    assert np.all(np.cross(b - a, c - a)[g == 0, 2] > 0)
    assert set(g) == {0, 1, 2}
    np.testing.assert_allclose(p[:, :2], uv)
    assert abs(abs(uv[:, 0]).min() - 0.31) < 1e-8
try:
    list(panels(u, u, flat, thickness=0.1, relief=lambda x, y: -0.2))
except ValueError:
    pass
else:
    raise AssertionError
print("panels passed")
if "--" in sys.argv:
    import bpy, bmesh
    from mathutils.bvhtree import BVHTree
    from itertools import combinations
    from collections import Counter

    trees = {}
    stats = Counter()
    for o in bpy.context.scene.objects:
        label = o.name.split()[0].split(".")[0]
        if label not in ["Crown", "Backing", "Lamella", "Pinion"]:
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)
        stats[label] += 1
        assert all(e.is_manifold and e.is_contiguous for e in bm.edges), o.name
        assert all(v.is_manifold for v in bm.verts), o.name
        assert bm.calc_volume(signed=True) > 0, o.name
        trees[o.name] = BVHTree.FromBMesh(bm)
        bm.free()
    print(stats)
    print(
        Counter(
            tuple(sorted([a.split()[0].split(".")[0], b.split()[0].split(".")[0]]))
            for a, b in combinations(trees, 2)
            if trees[a].overlap(trees[b])
        )
    )
