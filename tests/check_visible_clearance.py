"""Blender regression for a one-exposure correction from world-space samples."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.body_bind import guides  # noqa: E402
from operators.garment_grain import pose_copy  # noqa: E402
from operators.shot_clock import set_source_time  # noqa: E402
from operators.surface_finish import visible_clearance, protect_visibility  # noqa: E402


def check():
    scene = bpy.context.scene
    # Two disconnected panels closer together than the propagation radius.
    tri = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]])
    p = np.vstack((tri, tri + [0.012, 0, 0]))
    mesh = bpy.data.meshes.new("Panels")
    mesh.from_pydata(p.tolist(), [], [(0, 1, 2), (3, 4, 5)])
    source = bpy.data.objects.new("Panels", mesh)
    scene.collection.objects.link(source)
    source.location = (1.1, -0.4, 0.73)
    source.rotation_euler = (0.6, -0.4, 0.3)
    source.scale = (-1.2, 0.77, 1.8)
    times = (3.0, 3.25, 3.5)
    samples = dict(zip(times, [p, p + [0.03, 0, 0.08], p + [0.06, 0.02, 0.1]]))
    obj = pose_copy(scene, source, samples)
    obj.pass_index = 17
    set_source_time(scene, times[1])
    before = guides(obj, times)
    keys = obj.data.shape_keys.key_blocks
    values = {k.name: k.value for k in keys}
    # The baked pose is beyond reach of the Basis. Transform reflected local
    # +Z to the true outward world normal and expose two millimetres of skin.
    normal = np.array(obj.matrix_world)[:3, 2]
    normal /= np.linalg.norm(normal)
    first = before[1, :3].mean(0) + normal * 0.002
    other = before[1, 3:].mean(0) + normal * 0.004

    def view(cover, world):
        window = dict(cover=cover, world=[world.tolist()])
        return dict(skin=dict(metrics=dict(windows=[window])))

    wrong = view(91, other)
    beyond = before[1, 0] - 0.4 * (before[1, 1] - before[1, 0])
    key, report = visible_clearance(obj, {"edge": view(17, beyond + normal * 0.002)})
    assert key is None and report["hits"] == 0
    key, report = visible_clearance(obj, {"side": wrong})
    assert key is None and report["samples"] == report["moved"] == 0
    assert len(keys) == len(values)
    views = {"front": view(17, first), "side": wrong}
    key, report = visible_clearance(obj, views, gap=0.003)
    assert report["frame"] == times[1] and report["moved"] == 3
    assert report["samples"] == report["hits"] == 1
    np.testing.assert_allclose(report["peak_mm"], 5.0, atol=0.001)
    after = guides(obj, times)
    expected = before.copy()
    expected[1, :3] += normal * 0.005
    np.testing.assert_allclose(after, expected, atol=5.0e-7)
    assert all(keys[name].value == value for name, value in values.items())
    assert scene.frame_current + scene.frame_subframe == times[1]
    obj.shape_key_remove(key)
    np.testing.assert_allclose(guides(obj, times), before, atol=5.0e-7)
    source.pass_index = obj.pass_index
    obj["aw_fit_stretch"] = .035
    reference = pose_copy(scene, source, samples)
    reference.location.z += 0.002
    test = dict(
        veto=["occlusion"], issues=dict(occlusion=dict(world={"17": [first.tolist()]}))
    )
    key, info = protect_visibility(
        obj, reference, {"lens": {"skin": test}}, radius=0.01, feather=0.002
    )
    assert 0 < info["moved"] < 6
    recovered = guides(obj, times)
    np.testing.assert_allclose(recovered[[0, 2]], before[[0, 2]], atol=1.0e-6)
    np.testing.assert_allclose(recovered[:, 3:], before[:, 3:], atol=1.0e-6)
    assert (recovered[1, :3, 2] - before[1, :3, 2]).max() > 0.0019
    print(
        "PASS: world clearance, cover ID, disconnected panel, adjacent frames and removal"
    )


if __name__ == "__main__":
    check()
