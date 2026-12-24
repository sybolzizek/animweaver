"""Blender background check for rest-space cuts and signed guide clearances."""
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.panel_cut import trim_panel
from operators.guide_motion import directional_clearance

bpy.ops.mesh.primitive_cylinder_add(vertices=16, end_fill_type="NOTHING")
shell = bpy.context.object
group = shell.vertex_groups.new(name="support")
group.add([v.index for v in shell.data.vertices], 1.0, "REPLACE")
trim_panel(shell, lower=-0.33, upper=0.41)
assert len(shell.data.polygons) == 16
for vertex in shell.data.vertices:
    assert min(abs(vertex.co.z-z) for z in (-0.33, 0.41)) < 1e-5
    assert abs(group.weight(vertex.index) - 1) < 1e-6

tree = BVHTree.FromPolygons([(-1,0,-1),(1,0,-1),(1,0,1),(-1,0,1)], [(0,1,2,3)])
for sign in (1,-1):
    guides = np.array([[0,-sign*.03,0],[0,sign*.06,0],[3,0,0]])
    projected = directional_clearance(guides, tree, axis=1, outside=sign, gap=.01, reach=.12)
    assert np.allclose(projected[:,1], [sign*.01,sign*.06,0])
    assert guides[0,1] == -sign*.03
print("Worn guide checks passed")
