"""Run with Blender in background mode, using --python-exit-code 1."""

from pathlib import Path
import sys
import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from operators import garment_grain as gg  # noqa: E402
from operators.shot_clock import set_source_time, take_samples  # noqa: E402


def check():
    assert Path(gg.__file__).resolve().parent == root / "operators"
    bpy.ops.mesh.primitive_cube_add(size=0.1)
    ob = bpy.context.object
    scene = bpy.context.scene
    old = bpy.data.materials.new("Original")
    ob.data.materials.append(old)
    ob.data.materials.append(old)
    ob.shape_key_add(name="Basis")
    key = ob.shape_key_add(name="Stretch")
    key.data[1].co.z += 0.035
    key.value = 0
    key.keyframe_insert("value", frame=1)
    key.value = 1
    key.keyframe_insert("value", frame=2)
    scene.frame_set(2)
    bpy.ops.mesh.primitive_cube_add(size=0.04, location=(0.071, 0, 0))
    trim = bpy.context.object
    bpy.context.view_layer.update()
    leather = gg.leather(ob, 0, trim=[trim])
    assert old == ob.material_slots[1].material and old != leather
    coords = gg._read(ob.data.attributes["aw_grain_rest"].data, "vector")
    np.testing.assert_allclose(coords, gg._rest(ob))
    noise = [n for n in leather.node_tree.nodes if n.type == "TEX_NOISE"]
    assert noise
    for node in noise:
        source = node.inputs["Vector"].links[0].from_socket
        assert source.type == "VECTOR" and source.node.attribute_name == "aw_grain_rest"
    samples = gg.evaluate_folds(scene, ob, [1, 2])
    assert scene.frame_current == 2
    copy = gg.pose_copy(scene, ob, samples)
    for f, expected in samples.items():
        scene.frame_set(f)
        evaluated = copy.evaluated_get(bpy.context.evaluated_depsgraph_get())
        np.testing.assert_allclose(
            gg._read(evaluated.data.vertices, "co"), expected, atol=2e-6
        )
    assert ob.data.shape_keys.key_blocks["Stretch"].value == 1
    assert np.max(abs(samples[2] - samples[1])) > 0.02
    set_source_time(scene, 1.625)
    times = (*take_samples(1, 2, 6, ease=(.12,.2)), 4)
    dense = gg.evaluate_folds(scene, ob, times)
    assert scene.frame_current == 1 and scene.frame_subframe == .625
    assert np.max(abs(dense[times[2]] - dense[times[3]])) > .001
    second = gg.pose_copy(scene, ob, dense)
    for t, expected in dense.items():
        set_source_time(scene, t)
        mesh = second.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        np.testing.assert_allclose(gg._read(mesh.vertices, "co"), expected, atol=2e-6)

    # The final two poses in the documented slow motion are only .00838 frames
    # apart. A merged peak can leak the last shape into the entire take.
    times = take_samples(254, 277, 83, ease=(.06, .24))
    key.value = 0
    key.keyframe_insert("value", frame=254)
    key.value = 1
    key.keyframe_insert("value", frame=277)
    slow = gg.evaluate_folds(scene, ob, times)
    assert np.max(abs(slow[277] - slow[254])) > .02
    replay = gg.pose_copy(scene, ob, slow)
    for t, expected in slow.items():
        set_source_time(scene, t)
        mesh = replay.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        np.testing.assert_allclose(
            gg._read(mesh.vertices, "co"), expected, atol=2e-6, err_msg=f"frame {t}"
        )
    for a, b in ((1, 1.00001), (65536, 65536.001)):
        with np.testing.assert_raises_regex(ValueError, "too close"):
            gg.pose_copy(scene, ob, {a: slow[254], b: slow[277]})

    # Blender can report frame 0 with subframe -.25, but clamps it on write.
    # A camera marker must not override the caller's choice either.
    camera = bpy.data.objects.new("Cut", bpy.data.cameras.new("Cut"))
    scene.collection.objects.link(camera)
    original = camera.copy()
    scene.collection.objects.link(original)
    scene.timeline_markers.new("Cut", frame=1).camera = camera
    set_source_time(scene, -.25)
    scene.camera = original
    gg.evaluate_folds(scene, ob, [1, 2])
    assert scene.frame_current + scene.frame_subframe == -.25
    assert scene.camera == original
    scene.camera = None
    ob.modifiers.new("Change topology", "SUBSURF")
    with np.testing.assert_raises_regex(ValueError, "topology changed"):
        gg.evaluate_folds(scene, ob, [2])
    assert scene.frame_current + scene.frame_subframe == -.25
    assert scene.camera is None

    # A stretched panel with a matching inner sheet and one pinned seam vertex.
    layer = np.array([[0.0, 0.0, 0.0], [0.02, 0, 0], [0.02, 0.02, 0], [0, 0.02, 0]])
    rest = np.vstack((layer, layer - [0, 0, 0.003]))
    posed = rest.copy()
    posed[[1, 5], 0] += 0.03
    faces = np.array([[0, 1, 2], [0, 2, 3], [6, 5, 4], [7, 6, 4]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])
    pin = np.zeros(len(rest))
    pin[4] = 1
    out = gg.recover_folds(rest, posed, edges, faces, paired=True, pinned=pin)
    np.testing.assert_allclose(out[:4] - out[4:], posed[:4] - posed[4:])
    np.testing.assert_equal(out[0], posed[0])
    assert out[1, 0] < posed[1, 0]
    assert np.linalg.norm(out - posed, axis=1).max() <= 0.00500001

    def areas(v):
        a, b, c = v[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    assert np.all(
        (areas(out) * areas(posed)).sum(1) >= 0.35 * (areas(posed) ** 2).sum(1)
    )
    print("PASS: rest vector, material slots, pose cache, paired lining, pins and area")


if __name__ == "__main__":
    check()
