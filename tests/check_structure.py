import bpy as b
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.asset_structure import turn, polar, cut, place, relation, layer

b.ops.wm.read_factory_settings(use_empty=True)
m = b.data.materials.new("test")
m.use_nodes = True
r = turn("ring", [(1, 0), (2, 0), (2, 0.2), (1, 0.2)], m)
b.ops.mesh.primitive_cylinder_add(radius=0.1, depth=1)
c = b.context.object
c.data.materials.append(m)
arr = polar(6, 1.5)
cut(r, c, arr)
assert len(r.data.vertices) > 600
obs = place(c, arr)
v = relation(r, obs, reach=0.15, name="rim", material=m)
assert v.min() < 0.1 and v.max() > 0.5
layer(m, "rim", color=(1, 0, 0), metal=0, rough=0.8)
print("structure OK", len(v), v.min(), v.max())
b.ops.mesh.primitive_plane_add(size=2, location=(0, 0, 4))
plane = b.context.object
b.ops.mesh.primitive_cylinder_add(radius=0.09, depth=0.15, location=(0, 0, 4.075))
pin = b.context.object
try:
    relation(plane, [pin], reach=0.15, name="joint", require_hit=True)
except ValueError as e:
    assert "empty contact" in str(e)
else:
    raise AssertionError("missing coverage diagnostic")
field = relation(plane, [pin], reach=0.15, name="joint", refine=True)
assert field.max() > 0.7 and field.min() == 0
print("sparse contact OK", len(field), sum(field > 0), field.max())
