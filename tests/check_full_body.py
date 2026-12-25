"""Headless Blender checks for evaluated skin, native pins and FK agreement."""

import sys
from pathlib import Path
import bpy
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.costume_bind import bind, attach
from operators.body_bind import from_rig, key_poses, bind_section, guides, Skin
from operators.native_drape import simulate
from operators.garment_motion import clear_layer
from operators.soft_motion import skin as skin_vertices
from operators.wardrobe import obstacle

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 4
scene.frame_end = 12
scene.frame_set(8)
ad = bpy.data.armatures.new("Joint")
rig = bpy.data.objects.new("Test", ad)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
parent = None
for k, h, t in [
    ("base", (0, 0, 0), (0, 0.05, 0.3)),
    ("neck", (0, 0.05, 0.3), (0.04, 0, 0.45)),
    ("tip", (0.04, 0, 0.45), (0, 0, 0.58)),
]:
    bone = ad.edit_bones.new(k)
    bone.head = h
    bone.tail = t
    bone.parent = parent
    parent = bone
bpy.ops.object.mode_set(mode="OBJECT")


def patch(name, offset):
    m = bpy.data.meshes.new(name)
    m.from_pydata(
        [(-0.05, 0, 0.2), (0.05, 0, 0.2), (0.05, 0, 0.5), (-0.05, 0, 0.5)],
        [],
        [(0, 1, 2, 3)],
    )
    o = bpy.data.objects.new(name, m)
    scene.collection.objects.link(o)
    o.location.y = offset
    bpy.context.view_layer.update()
    return o


base = patch("base", 0)
bind(base, rig, {"base": [1, 1, 0, 0], "tip": [0, 0, 1, 1]})
cloth = patch("layer", -0.005)
skin = Skin(base, rig)
try:
    skin.transfer(cloth, reach=0.001)
except ValueError:
    pass
else:
    raise AssertionError("accepted out-of-range mesh")
assert not cloth.modifiers
np.testing.assert_allclose(skin.transfer(cloth, reach=0.02), 0.005, atol=1e-6)
section = patch("section", -0.005)
bind_section(section, rig, ["base", "neck", "tip"], [0.2, 0.32, 0.5])
fixed = patch("fixed", -0.005)
attach(fixed, rig, "tip")
body = from_rig(rig, ["base", "neck", "tip"])
q = (
    np.array([[[0.03, 0, 0], [0, 0.14, 0.12], [-0.12, -0.1, 0.06], [0.01, -0.05, 0.2]]])
    * np.linspace(0, 1, 9)[:, None, None]
)
slides = np.linspace(0, 1, len(q))[:, None] * [0.008, -0.013, 0.006]
key_poses(rig, body, q, start=4, glides={"neck": slides})
samples = guides(cloth, range(4, 13))
np.testing.assert_allclose(samples, guides(section, range(4, 13)), atol=1e-6)
np.testing.assert_allclose(
    samples[:, 2:], guides(fixed, range(4, 13))[:, 2:], atol=1e-6
)
assert scene.frame_current == 8
palette = body.transforms(q, glides={"neck": slides})
# One-hot weights agree with Blender's dual quaternion modifier. Reuse the
# skinned positions as the collision mesh in a separate fitting pass.
xyz = skin_vertices(samples[0], palette, [[1,0,0],[1,0,0],[0,0,1],[0,0,1]])
np.testing.assert_allclose(xyz, samples, atol=1e-6)
proxy = obstacle("body cache", xyz, [[0,1,2,3]], first=4)
np.testing.assert_allclose(guides(proxy, range(4,13)), samples, atol=1e-6)
for f, pose in enumerate(q, 4):
    scene.frame_set(f)
    for index, name in enumerate(body.names):
        bone = ad.bones[name]
        actual = rig.pose.bones[name].matrix @ bone.matrix_local.inverted()
        np.testing.assert_allclose(actual, palette[f - 4, index], atol=1e-6)
        ref = body.shifted({"neck": slides[f - 4]}).evaluate(
            pose, [(name, bone.tail_local, False)]
        )[0]
        np.testing.assert_allclose(rig.pose.bones[name].tail, ref, atol=1e-6)
empty = bpy.data.collections.new("No contact")
scene.collection.children.link(empty)
result = simulate(samples, [[0, 1, 2, 3]], [0, 0, 1, 1], empty, self_gap=0)
np.testing.assert_allclose(result[:, 2:], samples[:, 2:], atol=1e-4)
assert scene.frame_current == 12
print("FK, hard and soft attachments, cloth pins passed")

# A folded trim crosses an animated inner panel at the middle frame only.
panel = patch("moving panel", 0)
for f, y in [(4, 0), (5, -0.011), (6, 0)]:
    panel.location.y = y
    panel.keyframe_insert(data_path="location", frame=f)
points = np.array(
    [
        [
            [-0.04, -0.015, 0.24],
            [0.04, -0.015, 0.24],
            [0.04, -0.005, 0.46],
            [-0.04, -0.005, 0.46],
        ]
    ]
    * 3
)
clear, report = clear_layer(
    points,
    [[0, 1, 2, 3]],
    [0, -1, 0],
    [panel],
    [4, 5, 6],
    gap=0.003,
    reach=0.04,
    max_change=0.002,
    slope=0.2,
)
assert report["before"][1] > 0 and not any(report["after"]), report
assert np.max(clear[1, :, 1]) <= -0.014 + 1e-6
assert np.max(np.abs(np.diff((clear - points)[:, :, 1], axis=0))) <= 0.002001
assert scene.frame_current == 12
print("Animated layer check", report)
panel.animation_data_clear()
for f, y in [(4, 0), (4.5, -0.011), (5, 0)]:
    panel.location.y = y
    panel.keyframe_insert(data_path="location", frame=f)
sub, report = clear_layer(
    points, [[0, 1, 2, 3]], [0, -1, 0], [panel], [4, 4.5, 5],
    gap=0.003, reach=0.04, max_change=0.004, slope=0.2,
)
assert report["before"][1] > 0 and not any(report["after"]), report
np.testing.assert_allclose(sub, clear, atol=1e-6)
assert scene.frame_current == 12

if "--" in sys.argv:
    import json
    from operators.blender_motion import bake_deformation_motion, export_motion_gltf
    from operators.guided_cloth import capture

    folder = Path(sys.argv[sys.argv.index("--") + 1])
    garment = patch("garment", 0)
    capture(garment, result, first=4)
    baked = bake_deformation_motion(scene, garment, range(4,13), scene.collection)
    assert len(garment.data.shape_keys.key_blocks) == len(result) + 1
    assert len(baked.data.shape_keys.key_blocks) == len(result)
    np.testing.assert_allclose(guides(garment, range(4,13)), result, atol=1e-6)
    np.testing.assert_allclose(guides(baked, range(4,13)), result, atol=1e-6)
    export_motion_gltf(scene, [baked], folder / "garment.glb", first=4, last=12)
    (folder / "samples.json").write_text(json.dumps(dict(
        fps=scene.render.fps / scene.render.fps_base, xyz=result.tolist()
    )), encoding="utf-8")
