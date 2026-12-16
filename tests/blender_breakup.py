"""Run with Blender in background mode."""

import bpy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators/surface_edit"))
from blender_micro_surface import surface_breakup

mat = bpy.data.materials.new("Probe")
mat.use_nodes = True
tree = mat.node_tree
shader = tree.nodes.get("Principled BSDF")
vec = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
for _ in range(2):
    prior = [
        shader.inputs[k].links[0].from_node
        for k in ["Normal", "Base Color", "Roughness"]
        if shader.inputs[k].is_linked
    ]
    surface_breakup(
        tree, shader, vec, spacing=0.001, depth=0.0001, contrast=0.3, roughness_span=0.2
    )
    assert all(any(link.from_node == node for link in tree.links) for node in prior)
    assert all(
        shader.inputs[k].is_linked for k in ["Normal", "Base Color", "Roughness"]
    )
    assert all(link.is_valid for link in tree.links)
print("Surface stack passed")
