import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.surface_patches import cut, skin, bend

p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
f = [[0, 1, 2], [0, 2, 3]]
(patch,) = cut(p, f, p[:, 0], 0.5)
assert len(patch.points) == 5
np.testing.assert_allclose(patch.sample(p), patch.points)
assert len(cut(p, f, [1, -1, 1, -1])) == 1
assert len(cut(p, f, [-1, 1, -1, 1])) == 2
assert len(cut(p, f, [0, -1, 0, 1])[0].faces) == 1
v, t, k = skin(patch.points, patch.faces, 0.02)
edges = [(int(i), int(j)) for face in t for i, j in zip(face, np.roll(face, -1))]
assert len(set(edges)) == len(edges) and all((j, i) in set(edges) for i, j in edges)
q = bend(v, (0.75, 0, 0), (1, 0, 0), (0, 0, 1), 0.35)
np.testing.assert_allclose(q[v[:, 0] <= 0.75], v[v[:, 0] <= 0.75])
np.testing.assert_allclose(np.linalg.norm(q[:5] - q[5:], axis=1), 0.02)
assert q[:, 2].max() > 0.05
if "--" in sys.argv:
    import bpy
    import bmesh

    shards = [o for o in bpy.context.scene.objects if o.name.startswith("Shard ")]
    assert len(shards) == 7
    for ob in shards:
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        assert all(e.is_manifold and e.is_contiguous for e in bm.edges)
        assert all(v.is_manifold for v in bm.verts)
        assert ob.data.shape_keys.key_blocks["Lift"].value == 1
        bm.free()
    print("7 manifold shards")
print("patch checks passed")
