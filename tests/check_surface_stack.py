"""Array regression. Optional Blender check with Bracer.blend and trailing --."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.surface_stack import Stack
from operators.surface_panels import grid

p, f = grid(np.arange(5), np.arange(3))
s = Stack(p, f, (0, 0, 2))
all_faces = np.ones(len(f), bool)
s.add(p[f, 0].mean(1) < 1, 1)
try:
    s.add(all_faces, 0.1, clearance=0.02, slope=0.3, max_gap=0.1)
except ValueError:
    pass
else:
    raise AssertionError("gap not enforced")
assert s.count == 1
layer = s.add(all_faces, 0.1, clearance=0.02, slope=0.3)
np.testing.assert_allclose(layer.inner.reshape(3, 5)[0], [1.02, 1.02, 0.72, 0.42, 0.12])
np.testing.assert_allclose(layer.outer - layer.inner, 0.1)
assert (layer.support[p[:, 0] > 1] == -1).all()
print("stack checks passed")
if "--" in sys.argv:
    import bpy, bmesh
    from mathutils.bvhtree import BVHTree
    from itertools import combinations

    deps = bpy.context.evaluated_depsgraph_get()
    trees = []
    objects = (
        [bpy.data.objects["Lining"]]
        + sorted(
            [o for o in bpy.context.scene.objects if o.name.startswith("Plate")],
            key=lambda o: o.name,
        )
        + sorted(
            [o for o in bpy.context.scene.objects if o.name.startswith("Binding")],
            key=lambda o: o.name,
        )
    )
    assert len(objects) == 10
    for o in objects:
        bm = bmesh.new()
        bm.from_object(o, deps)
        bm.transform(o.matrix_world)
        assert all(e.is_manifold and e.is_contiguous for e in bm.edges)
        assert all(v.is_manifold for v in bm.verts)
        assert bm.calc_volume(signed=True) > 0
        if trees:
            pts = [v.co.copy() for v in bm.verts][len(bm.verts) // 2 :: 13]
            gaps = np.array([min(t.find_nearest(v)[3] for t in trees) for v in pts])
            print(o.name, len(pts), np.round(np.percentile(gaps, [0, 50, 100]), 6))
            assert gaps.min() > 0 and gaps.max() < 0.09
        trees.append(BVHTree.FromBMesh(bm))
        bm.free()
    assert not any(a.overlap(b) for a, b in combinations(trees, 2))
    print("10 shells, 45 clear pairs")
