"""A synthetic portrait library, native hair, rig, transferred tunic and solved trim."""

# ruff: noqa: E402
from pathlib import Path
import json
import sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import blender_motion, body_bind, costume_bind, guided_cloth
from operators.portrait_run import native_rig, curves, groom_pass

folder = Path(sys.argv[sys.argv.index("--") + 1])
assert groom_pass.add_strands is curves.add_strands
bpy.ops.wm.read_factory_settings(use_empty=True)


def check_return():
    scene = bpy.context.scene
    scene.render.fps = 24
    bpy.ops.import_scene.gltf(filepath=str(folder / "return.glb"))
    reference = json.loads((folder / "source.json").read_text())
    objects = {o["aw_source"]: o for o in scene.objects if "aw_source" in o}
    assert objects.keys() == reference.keys(), objects.keys()
    for name, value in [("Torso", 0.68), ("Trim", 0.22)]:
        mat = objects[name].active_material
        bs = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        assert abs(bs.inputs["Roughness"].default_value - value) < 1e-5
    assert any(
        n.type == "TEX_IMAGE" and n.image.size[0] == 2
        for n in objects["Tunic"].active_material.node_tree.nodes
    )
    for i in range(5):
        scene.frame_set(i)
        for name, root in objects.items():
            vertices = np.vstack(
                [
                    body_bind.guides(ob, [i])[0]
                    for ob in (root, *root.children_recursive)
                    if ob.type == "MESH"
                ]
            )
            err = np.linalg.norm(
                vertices[None, :, :] - np.array(reference[name][i])[:, None, :], axis=-1
            )
            assert err.min(axis=1).max() < 1e-5, (name, i, err.min(axis=1).max())


if sys.argv[-1] == "--return":
    check_return()
    (folder / "roundtrip.ok").write_text("passed")
    sys.exit(0)


def pbr(name, color, rough):
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    bs = mat.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = 0.15
    return mat


def panel(name, coords, mat, second=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords, [], [(0, 1, 2), (0, 2, 3)] if second else [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(mat)
    if second:
        mesh.materials.append(second)
        mesh.polygons[1].material_index = 1
    return obj


skin = pbr("Skin", (0.41, 0.14, 0.08), 0.43)
rest = np.array([[-0.2, 0, 0], [0.2, 0, 0], [0.2, 0, 0.4], [-0.2, 0, 0.4]], "f")
head = panel("Face", rest, skin, pbr("Other", (0.1, 0.15, 0.3), 0.52))
head.data.uv_layers.new(name="FLAME")
head.data.uv_layers.new(name="Iris").data.foreach_set(
    "uv", [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1]
)
tree = skin.node_tree
tex = tree.nodes.new("ShaderNodeTexImage")
uv = tree.nodes.new("ShaderNodeUVMap")
uv.uv_map = "Iris"
tree.links.new(uv.outputs[0], tex.inputs[0])
tex.image = bpy.data.images.new("Iris", width=2, height=2, float_buffer=True)
tex.image.pixels[:] = [0.5, 0.4, 0.3, 1.0] * 4
tex.image.pack()
gamma = tree.nodes.new("ShaderNodeGamma")
gamma.inputs["Gamma"].default_value = 2
tree.links.new(tex.outputs["Color"], gamma.inputs["Color"])
tree.links.new(gamma.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
head.shape_key_add(name="Basis")
groom = curves.add_strands(
    "Strands",
    [[[-0.1, 0, 0.38], [0, 0, 0.47], [0.1, 0, 0.38]]],
    [0.016, 0.01, 0.003],
    curves.shader("Hair shader", 0.85, 0.51),
    bpy.context.collection,
    head,
)
film = pbr("Film", (0.8, 0.8, 0.8), 0.2)
tree = film.node_tree
mix = tree.nodes.new("ShaderNodeMixShader")
mix.inputs[0].default_value = 0.025
tree.links.new(tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
tree.links.new(tree.nodes.new("ShaderNodeBsdfAnisotropic").outputs[0], mix.inputs[2])
tree.links.new(mix.outputs[0], tree.nodes["Material Output"].inputs[0])
lower = panel("Lower", rest * 0.25 + [0, -0.02, 0.03], film)
lower.parent = head
fields = {k: np.zeros_like(rest) for k in ("Blink_L", "Blink_R", "Smile", "UpperLip")}
fields["Smile"][0, 1] = -0.047
np.savez(
    folder / "controls.npz",
    joints=np.zeros((5, 3)),
    weights=np.tile([0.0, 1.0, 0.0, 0.0, 0.0], (4, 1)),
    expression=[],
    **fields,
)
rig = native_rig.install(folder, head, lambda a: a, rest)
group = native_rig.portrait_collection(rig)
extra = curves.add_strands(
    "New lock",
    [[[0, 0, 0], [0, 0, 0.1]]],
    0.02,
    groom.active_material,
    bpy.context.collection,
    head,
)
assert extra.name in group.objects
bpy.data.objects.remove(extra, do_unlink=True)
bpy.data.libraries.write(str(folder / "legacy.blend"), set(bpy.context.scene.objects))
bpy.data.libraries.write(str(folder / "head.blend"), {group})
bpy.ops.wm.read_factory_settings(use_empty=True)
legacy = body_bind.append_portrait(
    folder / "legacy.blend", bpy.context.scene.collection
)
assert {o.name for o in legacy.children_recursive} == {"Face", "Lower", "Strands"}
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 24
scene.frame_start = 5
scene.frame_end = 9
scene.frame_set(5)
arm = bpy.data.armatures.new("Body")
rig = bpy.data.objects.new("Body", arm)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
bone = arm.edit_bones.new("neck")
bone.head = (0, 0, 0.5)
bone.tail = (0, 0, 1)
bpy.ops.object.mode_set(mode="OBJECT")
body = panel("Torso", rest * 2, pbr("Undercoat", (0.04, 0.05, 0.07), 0.8))
costume_bind.bind(body, rig, {"neck": np.ones(4)})
shirt = panel("Tunic", rest * 2 + [0, -0.01, 0], body.active_material)
shirt.material_slots[0].link = "OBJECT"
shirt.active_material = pbr("Silk", (0.02, 0.09, 0.24), 0.61)
shirt.data.uv_layers.new().data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
image = bpy.data.images.new("dye", width=2, height=2)
image.pixels[:] = [0.2, 0.4, 0.6, 1.0] * 4
image.pack()
tree = shirt.active_material.node_tree
tex = tree.nodes.new("ShaderNodeTexImage")
tex.image = image
tree.links.new(tex.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
trim = panel("Trim", rest * 0.25, body.active_material)
samples = np.stack([rest * 0.25 + [i * 0.022, -0.03, 0.43] for i in range(5)])
guided_cloth.capture(trim, samples, first=5)
for i in range(5):
    f = 5 + i
    rig.pose.bones[0].rotation_euler.z = i * 0.065
    rig.pose.bones[0].rotation_mode = "XYZ"
    rig.pose.bones[0].keyframe_insert(data_path="rotation_euler", frame=f)
scene.frame_set(5)
bpy.ops.wm.save_as_mainfile(filepath=str(folder/"body.blend"),copy=True)
portrait = body_bind.append_portrait(folder / "head.blend", scene.collection)
head = next(o for o in portrait.children if o.name == "Face")
groom = next(o for o in portrait.children if o.type == "CURVES")
parts = body_bind.assemble(
    rig,
    body,
    mounts={"face": (portrait, "neck", Matrix.Translation((0, 0, 0.8)))},
    skins={"shirt": (shirt, 0.03)},
    solved={"trim": trim},
)
assert set(parts) == {"body", "face", "groom", "shirt", "trim"}
for i in range(5):
    f = 5 + i
    jaw = portrait.pose.bones["Jaw"]
    jaw.rotation_euler.x = i * 0.045
    jaw.keyframe_insert(data_path="rotation_euler", frame=f)
    key = head.data.shape_keys.key_blocks["Smile"]
    key.value = i / 4
    key.keyframe_insert(data_path="value", frame=f)
frames = range(5, 10)
original = {
    o.name: body_bind.guides(o, frames)
    for group in parts.values()
    for o in group
    if o.type == "MESH"
}
np.testing.assert_allclose(original["Face"][0], rest + [0, 0, 0.8], atol=1e-6)
np.testing.assert_allclose(original["Trim"], samples, atol=1e-6)
assert np.ptp(original["Face"][:, 0, 1]) > 0.03
delivery = bpy.data.collections.new("Delivery")
scene.collection.children.link(delivery)
mats = {body.active_material: pbr("Body finish", (0.04, 0.05, 0.07), 0.68)}
objects = blender_motion.bake_character(scene, parts, frames, delivery, materials=mats)
assert scene.frame_current == 5
for ob in objects:
    label = ob["aw_source"]
    if label == "Face":
        texture = next(
            n for n in ob.active_material.node_tree.nodes if n.type == "TEX_IMAGE"
        )
        np.testing.assert_allclose(
            texture.image.pixels[:3], [0.25, 0.16, 0.09], atol=1e-4
        )
        assert head.active_material != ob.active_material
    points = body_bind.guides(ob, frames)
    if label == "Strands":
        assert (
            len(ob.data.vertices) == 12
            and ob.active_material["aw_approximation"] == "hair_to_pbr"
        )
        for i, f in enumerate(frames):
            scene.frame_set(f)
            root = groom.matrix_world @ Vector((-0.1, 0, 0.38))
            np.testing.assert_allclose(points[i, :4].mean(0), root, atol=1e-5)
        original[label] = points
    else:
        np.testing.assert_allclose(points, original[label], atol=1e-6)
assert groom.active_material.name == "Hair shader"
blender_motion.export_motion_gltf(
    scene, objects, folder / "character.glb", first=5, last=9
)
(folder / "source.json").write_text(
    json.dumps({k: v.tolist() for k, v in original.items()})
)
