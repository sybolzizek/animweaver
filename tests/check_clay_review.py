"""Run in a fresh Blender background process with --python-exit-code 1."""

from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from clay_review import coat, isolation, square_camera  # noqa: E402


def link(name, data, collection):
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    return obj


def check():
    scene = bpy.data.scenes.new("Review test")
    stage = bpy.data.collections.new("Set")
    scene.collection.children.link(stage)
    camera = link("Film", bpy.data.cameras.new("Film"), scene.collection)
    crop = link("Insert", camera.data.copy(), scene.collection)
    camera.data.shift_x, camera.data.shift_y = 0.025, -0.036
    camera.data.lens = 49
    locked = camera.data.lens, camera.data.shift_x, camera.data.shift_y
    mesh = bpy.data.meshes.new("Linked")
    actor = link("Actor", mesh, scene.collection)
    wall = link("Prop", mesh, stage)
    clayless = link("No slots", bpy.data.meshes.new("Unpainted"), scene.collection)
    head = link("Deformed", bpy.data.meshes.new("Face"), scene.collection)
    mesh.materials.append(bpy.data.materials.new("Skin"))
    mesh.materials.append(bpy.data.materials.new("Corneal film"))
    source = mesh.materials[0]
    head.data.materials.append(source)
    head.data.materials.append(mesh.materials[1])
    key = link("Key", bpy.data.lights.new("Test", "AREA"), scene.collection)
    isolation(scene, [actor, clayless, head], keep=("Corneal",))
    assert wall.hide_render and key.hide_render and not actor.hide_render
    assert wall.material_slots[0].material == source
    assert actor.material_slots[0].material != source
    assert actor.material_slots[1].material == mesh.materials[1]
    assert head.data.materials[0] == actor.material_slots[0].material
    assert head.data.materials[1] == mesh.materials[1]
    assert clayless.material_slots[0].material == actor.material_slots[0].material
    view_layer = scene.view_layers[0]
    camera.data.dof.use_dof = True
    camera.data.dof.aperture_blades = 6
    for i, (x, y, side) in enumerate(
        [(720, 304, 608), (619, 387, 313), (810, 272, 455)]
    ):
        camera.location = (i * 0.1, 0, 0.3)
        camera.rotation_euler.z = i * 0.16
        view_layer.update()
        scene.render.resolution_x, scene.render.resolution_y = 1440, 608
        points = [Vector(p) for p in [(0.2, -0.15, -2), (-0.3, 0.12, -3), (0, 0, -4)]]
        source_uv = [world_to_camera_view(scene, camera, p) for p in points]
        scene.render.resolution_x = scene.render.resolution_y = 800
        camera.data.dof.focus_distance = 1.5 + i
        camera.data.dof.aperture_fstop = 4 + i
        for inherit in (False, True):
            crop.data.dof.use_dof = False
            square_camera(scene, camera, crop, (x, y, side), inherit_focus=inherit)
            view_layer.update()
            for p, uv in zip(points, source_uv):
                dest = world_to_camera_view(scene, crop, p)
                assert abs((dest.x - 0.5) * side + x - uv.x * 1440) < 0.002
                assert abs((0.5 - dest.y) * side + y - (1 - uv.y) * 608) < 0.002
            assert crop.data.dof.use_dof == inherit
            if inherit:
                assert crop.data.lens == camera.data.lens
                assert crop.data.dof.focus_distance == 1.5 + i
                assert crop.data.dof.aperture_fstop == 4 + i
                assert crop.data.dof.aperture_blades == 6
        assert locked == (camera.data.lens, camera.data.shift_x, camera.data.shift_y)
        assert sum(o.type == "LIGHT" and not o.hide_render for o in scene.objects) == 3
    camera.data.sensor_width = 120
    square_camera(scene, camera, crop, (720, 304, 1320), inherit_focus=True)
    assert abs(crop.data.sensor_width - 110) < 1e-5
    for invalid in ((720, 304, 1), (float("nan"), 304, 300)):
        try:
            square_camera(scene, camera, crop, invalid, inherit_focus=True)
        except ValueError:
            assert abs(crop.data.sensor_width - 110) < 1e-5
        else:
            raise AssertionError("Invalid sensor crop accepted")
    try:
        square_camera(scene, camera, camera, (720, 304, 608))
    except ValueError:
        pass
    else:
        raise AssertionError("Source camera overwritten")
    coat(scene, stage=stage, powers={key.name: 9})
    assert key.data.energy == 9
    assert actor.material_slots[0].material != wall.material_slots[0].material
    assert not scene.render.use_compositing
    print("Clay review passed: linked meshes, optics, lighting and set separation")


if __name__ == "__main__":
    check()
