"""Blender regression for post-modifier contact checks."""

import sys
from pathlib import Path
import bpy as b

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.tailoring import crossing_faces, static_layer

b.ops.wm.read_factory_settings(use_empty=True)
b.ops.mesh.primitive_cube_add()
cube = b.context.object
b.ops.mesh.primitive_plane_add(size=4, location=(0, 0, 1.1))
plane = b.context.object
assert not crossing_faces(plane, cube)
proxy = static_layer([cube])
assert len(proxy.objects) == 1
plane.modifiers.new("Lining", "SOLIDIFY").thickness = 0.3
assert crossing_faces(plane, cube)
assert crossing_faces(plane, proxy.objects[0])
print("evaluated contact OK")

from operators.tailoring import fit_layer

b.ops.mesh.primitive_grid_add(
    x_subdivisions=8, y_subdivisions=8, size=1.5, location=(0, 0, 1.1)
)
ref = b.context.object
drape = ref.copy()
drape.data = ref.data.copy()
b.context.collection.objects.link(drape)
for v in drape.data.vertices:
    v.co.z -= 0.24 * (1 - v.co.x**2 - v.co.y**2)
drape.modifiers.new("Lining", "SOLIDIFY").thickness = 0.012
b.context.view_layer.update()
assert crossing_faces(drape, cube)
fixed = fit_layer(drape, ref, [cube], gap=0.025, reach=0.6)
assert not crossing_faces(fixed, cube)
assert crossing_faces(drape, cube)
assert fixed.data is not drape.data
print("projection OK")
