from pathlib import Path
import sys
from mathutils import Vector, Quaternion
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.grip_ik import reach, contact_travel, safe_curl

a, b = Vector((0.24, 0, 0)), Vector((0, 0.23, 0))
q = Quaternion((0, 1, 0), 1.4)
for target in [Vector((0.18, 0.14, 0.11)), Vector((0.63, 0.15, -0.1))]:
    u, v, w, e = reach(a, b, target, (0, 0, -1), q)
    assert abs((u @ a + u @ v @ b - target).length - e) < 1e-5
    assert abs((u @ v @ w).dot(q)) > 0.9999
tree = BVHTree.FromPolygons(
    [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(0, 1, 2, 3)]
)


def distance(f):
    return contact_travel(
        [(0, 0, 0.03 - 0.05 * f), (0, 0.02, 0.045 - 0.05 * f)],
        tree,
        (0, 0, -1),
        gap=0.001,
    )


assert distance(1) < 0
assert abs(safe_curl(distance) - 0.58) < 1e-5
assert contact_travel([(2, 2, 0)], tree, (0, 0, 1)) is None
print("Reach, orientation, first contact and missing support checks passed")
