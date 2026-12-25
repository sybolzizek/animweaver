"""Blender, factory scene. No actor, external clip or render required."""

import sys
from pathlib import Path

import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "tests")]
from operators.body_bind import dressed_motion, guides  # noqa: E402
from operators.shot_clock import set_source_time  # noqa: E402
from test_trunk_response import skin  # noqa: E402


def check():
    scene = bpy.context.scene
    p, faces = skin()

    def mesh(name, lo, hi, offset):
        keep = (p[:, 2] >= lo) & (p[:, 2] <= hi)
        ix = np.cumsum(keep) - 1
        vertices = p[keep] * [1 + offset, 1 + offset, 1]
        me = bpy.data.meshes.new(name)
        me.from_pydata(vertices.tolist(), [], ix[faces[keep[faces].all(1)]].tolist())
        me.uv_layers.new(name="Fabric")
        me.attributes.new("aw_test", "FLOAT", "POINT").data[2].value = 0.37
        obj = bpy.data.objects.new(name, me)
        scene.collection.objects.link(obj)
        obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Compress")
        key.data.foreach_set("co", (vertices * 0.985).astype("f").ravel())
        for t in (0, 3):
            key.value = t / 3
            key.keyframe_insert("value", frame=t)
            obj.location = (1 + 0.025 * t, -0.5, 0.0)
            obj.rotation_euler.z = 0.06 * t
            obj.keyframe_insert("location", frame=t)
            obj.keyframe_insert("rotation_euler", frame=t)
        obj.modifiers.new("Deform", "SMOOTH").factor = 0
        if name != "body":
            shell = obj.modifiers.new("Thickness", "SOLIDIFY")
            shell.thickness = 0.001
            shell.show_viewport = False
        obj.modifiers.new("Finish", "SUBSURF").render_levels = 3
        return obj

    body = mesh("body", 0, 2, 0.0)
    shirt = mesh("shirt", 1.2, 1.4, 0.03)
    hair = mesh("hair", 1.35, 1.44, 0.08)
    hair.hide_render = True
    layers = [
        dict(name="shirt", obj=shirt, gap=0.004, inertia=0.15),
        dict(name="hair", obj=hair, kind="hair", pins=[0, 1]),
    ]
    times = [0.0, 1.5, 3.0]
    set_source_time(scene, -0.25)
    copies, report = dressed_motion(scene, body, layers, times, passes=2)
    assert scene.frame_current + scene.frame_subframe == -0.25
    assert (
        report["frames"] == times
        and report["fps"] == scene.render.fps / scene.render.fps_base / 1.5
    )
    assert len(report["layers"]["hair"]["frames"]) == 3
    assert report["trunk"][0]["peak_mm"] == 0
    assert report["trunk"][-1]["peak_mm"] > 0.5
    for ob in (body, shirt, hair):
        copy = copies[ob.name]
        if ob != body:
            assert copy["aw_fit_stretch"] == report["layers"][ob.name]["stretch"]
        assert ob.hide_render == (ob == hair) and not copy.hide_render
        assert ob.data != copy.data and "Compress" in ob.data.shape_keys.key_blocks
        assert copy.data.uv_layers[0].name == "Fabric"
        assert abs(copy.data.attributes["aw_test"].data[2].value - 0.37) < 1.0e-6
        assert copy.modifiers[-1].render_levels == 3
        assert ob.modifiers[-1].show_viewport and copy.modifiers[-1].show_viewport
        if ob != body:
            assert (
                not ob.modifiers[1].show_viewport
                and not copy.modifiers[0].show_viewport
            )
            assert abs(copy.modifiers[0].thickness - 0.001) < 1.0e-7
        assert [m.type for m in ob.modifiers][1:] == [m.type for m in copy.modifiers]
        ob.modifiers[-1].show_viewport = copy.modifiers[-1].show_viewport = False
        raw, result = guides(ob, times), guides(copy, times)
        if ob == hair:
            np.testing.assert_allclose(result[:, :2], raw[:, :2], atol=2.0e-6)
        if ob == body:
            shift = np.linalg.norm(raw - result, axis=2).max(axis=1)
            np.testing.assert_allclose(
                shift * 1000, [r["peak_mm"] for r in report["trunk"]], atol=0.001
            )
        ob.modifiers[-1].show_viewport = True

    set_source_time(scene, 0.75)
    assert abs(copies["body"].data.shape_keys.key_blocks[1].value - 0.5) < 1.0e-6
    set_source_time(scene, -0.25)
    with np.testing.assert_raises_regex(ValueError, "uniformly"):
        dressed_motion(scene, body, layers, [1, 2, 4])
    body.modifiers.new("Changing cage", "ARRAY")
    before = len(scene.objects)
    with np.testing.assert_raises_regex(ValueError, "topology changed"):
        dressed_motion(scene, body, layers, times)
    assert scene.frame_current + scene.frame_subframe == -0.25
    assert len(scene.objects) == before and shirt.modifiers[-1].show_viewport
    print("dressed_motion passed", report["trunk"][-1])


if __name__ == "__main__":
    check()
