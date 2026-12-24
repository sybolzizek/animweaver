"""Run with aw.cmd blender. Synthetic geometry only. No source .blend required."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from operators import relief_blender as stage, rain_surface
from operators.pocket_prop import finish


def check_bracket(root, mat):
    # A subpixel spike on an extruded poly curve formerly grew by several metres.
    path = [
        [-0.5, -0.5],
        [0.5, -0.5],
        [0.5, 0.5],
        [0.1, 0.5],
        [0.09999, 0.23],
        [0.09998, 0.5],
        [-0.5, 0.5],
    ]
    hole = [[-0.34, -0.22], [-0.34, 0.12], [-0.09, 0.12], [-0.09, -0.22]]
    src = root / "bracket.npz"
    np.savez_compressed(src, path0=path, path1=hole)
    count = len(bpy.data.objects)
    mesh = stage.cutwork(
        "Bracket", src, mat, width=0.61, height=0.65, depth=0.013, edge=0.00145
    )
    assert not mesh.validate() and len(mesh.polygons) > 0
    assert len(bpy.data.objects) == count
    xyz = np.array([v.co[:] for v in mesh.vertices])
    np.testing.assert_allclose(np.ptp(xyz, axis=0), [0.61, 0.65, 0.013], atol=0.003)
    np.savez_compressed(src, path0=np.array(path) * 10)
    try:
        stage.cutwork(
            "Invalid", src, mat, width=0.6, height=0.6, depth=0.013, edge=0.00145
        )
    except ValueError:
        pass
    else:
        raise AssertionError("oversized loops accepted")
    assert len(bpy.data.objects) == count


def check_horizon():
    z = np.full((62, 104), 7.0)
    z[10:45, 20:79] = 1.0
    depth = stage.radial_field(
        z, np.ones_like(z), radius=100, span=1.4, parallax=0.6, travel=6
    )
    assert np.ptp(depth) > 0
    for axis in (0, 1):
        slope = np.abs(np.diff(1 / depth, axis=axis)).max()
        assert slope * 6 * 104 / 1.4 <= 0.260001


def check_view(scene):
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    cam = bpy.data.objects.new("Survey", bpy.data.cameras.new("Survey"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    stage.vertical_camera(cam, [0.6, -1.3, 0.8, np.pi / 2, 38.0, 0.061])
    bpy.context.view_layer.update()
    uv = np.array([0.64, 0.31])
    aim = stage.mount_point(cam, scene, uv, Vector((0, 4, 0)), Vector((0, -1, 0)))
    pin = world_to_camera_view(scene, cam, aim)
    np.testing.assert_allclose([pin.x, 1 - pin.y], uv, atol=1e-5)
    assert abs(aim.y - 4) < 1e-5
    # Independent analytic measurement, not just an inverse projection round trip.
    center = world_to_camera_view(scene, cam, Vector((0.6, 4, 0.8)))
    np.testing.assert_allclose(
        [center.x, 1 - center.y], [0.5, 0.5 + 0.061 * 1280 / 720], atol=1e-5
    )


def check_rain(scene, mat):
    col = scene.collection
    obj = rain_surface.rainfall(
        col,
        [[0, 0, 0], [1, 1, 3]],
        mat,
        density=22,
        velocity=(0.25, 0, -3),
        shutter=0.008,
        fps=24,
        near_fade=(0.1, 0.7),
    )
    rows = [o for o in col.objects if o.get("aw_part") == "rain"]
    assert len(rows) == 3 and len({o.data for o in rows}) == 1
    scene.frame_set(3)
    initial = obj.location.copy()
    scene.frame_set(4)
    np.testing.assert_allclose(
        obj.location - initial, [0.25 / 24, 0, -3 / 24], atol=1e-5
    )
    assert rain_surface.film("Water").node_tree.animation_data.drivers
    for f in (23, 24, 25):
        scene.frame_set(f)
        np.testing.assert_allclose(
            np.diff(sorted(o.location.z for o in rows)), [3.0, 3.0], atol=1e-5
        )


m = finish("Iron", (0.05, 0.06, 0.07), 0.65, 0.38)
with TemporaryDirectory() as tmp:
    check_bracket(Path(tmp), m)
check_horizon()
check_view(bpy.context.scene)
check_rain(bpy.context.scene, m)
print("PASS: bounded cutwork, parallax, off-axis camera and periodic rain")
