"""Run via aw.cmd blender media-tools/reference-materials/tests/check_card_fibres_blender.py."""

import bpy
import numpy as np

from operators.groom_finish import _card_rows, card_fibres, read_uniform


# Two adjacent strips crossing the crown with both tips down. Shuffle quad
# order and cycle the first corner to prevent dependence on OBJ indexing.
arch = np.linspace(-np.pi / 2, np.pi / 2, 13)
rows = np.stack(
    [
        np.column_stack(
            (0.12 * np.sin(arch), np.full_like(arch, y), 0.32 * np.cos(arch))
        )
        for y in (-0.018, 0.0, 0.018)
    ],
    axis=1,
)
points = rows.reshape(-1, 3)
quads = np.array(
    [
        np.roll((j, j + 3, j + 4, j + 1), j % 4)
        for j in range(len(points) - 3)
        if j % 3 < 2
    ]
)[::-1]
strips = list(_card_rows(points, quads))
assert len(strips) == 4
assert sum(len(q) - 1 for q in strips) == len(quads)

collection = bpy.context.scene.collection
mesh = bpy.data.meshes.new("Card")
mesh.from_pydata(points.tolist(), [], quads.tolist())
mesh.update()
card = bpy.data.objects.new("Drape", mesh)
collection.objects.link(card)
card.location = (0.2, 0.1, 0.3)
card.rotation_euler.z = 0.5
card.pass_index = 27
card.shape_key_add(name="Basis")
key = card.shape_key_add(name="Lift")
for v in key.data:
    v.co.z += 0.04
key.value = 1.0

fibres = card_fibres(card, collection, count=240)
custom = bpy.data.materials.new("Override")
copy = card_fibres(card, collection, count=240, material=custom)
bpy.context.view_layer.update()
p, radius = read_uniform(fibres)
assert fibres.type == "CURVES" and fibres.pass_index == 27 and fibres.parent == card
assert copy.active_material == custom
assert any(
    n.type == "BSDF_HAIR_PRINCIPLED" for n in fibres.active_material.node_tree.nodes
)
np.testing.assert_allclose(fibres.matrix_world, card.matrix_world)
np.testing.assert_array_equal(p, read_uniform(copy)[0])
np.testing.assert_allclose(p[:, 0, 0], 0.0, atol=1e-6)
np.testing.assert_allclose(p[:, 0, 2], 0.36, atol=1e-6)
assert np.max(np.abs(p[:, 0, 1])) <= 0.018
assert p.shape == (240, 64, 3) and np.isfinite(p).all()
assert np.all(p[:, -1, 2] < 0.12)
assert np.min(p[:, -1, 0]) < -0.11 and np.max(p[:, -1, 0]) > 0.11
assert np.all(np.diff(radius, axis=1) < 0.0) and radius.min() > 0.0
assert np.ptp(radius[:, 0]) > 0.0
assert not card.hide_render and key.value == 1.0
np.testing.assert_allclose([v.co[:] for v in mesh.vertices], points, atol=1e-6)
print("Quad flow, evaluated roots, deterministic Cycles fibres and taper OK")
