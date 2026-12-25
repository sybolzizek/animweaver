"""Blender regression for a held prop on a moving contact and a blocked insert."""
from math import isclose
import bpy
import numpy as np
from mathutils import Vector, Quaternion
from operators.contact_audit import contact_counts
from operators.contact_dock import orientation
from operators.hand_reach import rig_for
from operators.sheltered_contact import sustain, finger_pad
from operators.contact_view import clear_insert, surface_insert
from operators.contact_window import contain, deflect_detail
from operators.shot_clock import set_source_time, take_samples


def crossing():
    from operators.blender_motion import evaluated_mesh_digest
    from operators.body_bind import guides
    from operators.strike_surface import probes
    from operators.surface_finish import audit_layers

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_cube_add(size=1)
    fixed = bpy.context.object
    sub = fixed.modifiers.new("Render only", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.levels, sub.render_levels = 0, 1
    bpy.ops.mesh.primitive_cube_add(size=.8)
    moving = bpy.context.object
    for t, x in ((-1, -2), (-.5, 0), (0, 2), (1, 2), (2, -2)):
        moving.location = (x, .2, .15)
        moving.keyframe_insert("location", frame=t)
    groups = {"A": [fixed], "B": [moving]}
    pairs = [("A", "B")]
    times = take_samples(1, 2, 3) + take_samples(0, -1, 3)
    set_source_time(scene, -.25)
    previous = moving.location.copy()
    hits = contact_counts(scene, groups, pairs, iter(times))
    assert tuple(hits) == times
    assert [t for t in times if hits[t]["A/B"]] == [1.5, -.5], hits
    assert scene.frame_current + scene.frame_subframe == -.25 and sub.levels == 0
    assert (moving.location - previous).length < 1e-6
    layers = audit_layers(scene, fixed, [moving], times)
    assert [t for t in times if layers[t][moving.name]] == [1.5, -.5]
    xyz = guides(moving, times)
    np.testing.assert_allclose(xyz.mean(axis=1)[:, 0], [2, 0, -2] * 2, atol=1e-6)
    for t in (1.5, -.5):
        assert abs(evaluated_mesh_digest(scene, moving, t)["world"][0][3]) < 1e-6
    probe = probes(scene, times, {"tip": [moving]}, [fixed], (1, 0, 0))
    assert [t for t, p in zip(times, probe) if p["tip"][1] is not None] == [1.5, -.5]
    assert scene.frame_current + scene.frame_subframe == -.25
    set_source_time(scene, 1.75)
    try:
        contact_counts(scene, {**groups, "B": []}, pairs, times)
    except ValueError as error:
        assert "Empty collision surface" in str(error)
    else:
        raise AssertionError("Missing collider accepted")
    assert scene.frame_current + scene.frame_subframe == 1.75 and sub.levels == 0
    print("Polygon pairs by source time:", hits)


def camera_clock():
    from bpy_extras.object_utils import world_to_camera_view
    from operators.ensemble_orbit import key_window

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.object.camera_add(location=(0, 0, 0), rotation=(0, 0, 0))
    cam = scene.camera = bpy.context.object
    cam.rotation_mode = "QUATERNION"
    cam.data.shift_y = .053
    focus = cam.data.dof
    focus.focus_distance = 3
    times = take_samples(-.5, 1, 4)
    upper = [(0, 1 + t * t, -2) for t in times]
    lower = [[(0, -1, -2)]] * len(times)
    moves = contain(scene, iter(times), upper, lower)
    for t, (back, up) in zip(times, moves, strict=True):
        set_source_time(scene, t)
        assert back > 0 and (cam.location - Vector((0, up, back))).length < 1e-5
        assert isclose(focus.focus_distance, 3 + back, abs_tol=1e-5)
        assert 1 - world_to_camera_view(scene, cam, Vector((0, 1+t*t, -2))).y >= .142 - 1e-5
        assert 1 - world_to_camera_view(scene, cam, Vector((0, -1, -2))).y <= .89 + 1e-5
    for dense in ((2, 2.001), (.501,)):
        try:
            contain(scene, dense, upper[:len(dense)], lower[:len(dense)])
        except ValueError as error:
            assert "0.01" in str(error)
        else:
            raise AssertionError("Merging nearby camera keys accepted")
    rows = [(f, f, -2, 0, 0, 0, 0, 30+f, 0) for f in (2.25, 2.5, 2.75)]
    key_window(cam, iter(rows))
    for f, x, *rest in rows:
        set_source_time(scene, f)
        assert abs(cam.location.x - x) < 1e-6 and abs(cam.data.lens - (30+f)) < 1e-5
    set_source_time(scene, -.25)
    bpy.ops.mesh.primitive_cube_add(size=.1)
    layer = bpy.context.object
    args = (scene, [layer], (0, 0, 0), [(0, 0, 0)])
    try:
        deflect_detail(*args, -.5, 1, .1)
    except ValueError as error:
        assert "whole-frame" in str(error) and layer.data.shape_keys is None
    else:
        raise AssertionError("Fractional pressure key interval accepted")
    result = deflect_detail(*args, -1., 1., .1)
    assert result["layers"] and layer.data.shape_keys.key_blocks["Grip pressure"].value > .99
    assert scene.frame_current + scene.frame_subframe == -.25


def empty(name):
    ob = bpy.data.objects.new(name,None)
    bpy.context.scene.collection.objects.link(ob)
    ob.rotation_mode='QUATERNION'
    return ob


def exercise(holder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    guard='L' if holder=='R' else 'R'
    points=np.array([[.17,-.36,.05],[-.17,-.36,.05]])
    data={'rest':points}
    for i,side in enumerate('LR'):
        h=1-2*i
        data[side+'joints']=np.array([[.19*h,0,0],[.28*h,-.16,-.23],[.17*h,-.28,.05]])
        data[side+'basis']=np.array([[0,1,0],[-1,0,0],[0,0,1]],float)
        data[side+'finger']=np.zeros((2,1,2))
        data[side+'finger'][1,0,i]=1
    body=empty('Root')
    hand=rig_for(body,data)
    prop,socket=empty('Tool'),empty('Socket')
    for frame in (1,4,9,13):
        socket.location=(.04*(frame-4)/9,-.33,.04)
        socket.keyframe_insert('location',frame=frame)
        socket.rotation_quaternion=Quaternion((0,0,1),.05*frame)
        socket.keyframe_insert('rotation_quaternion',frame=frame)
    s.frame_set(4)
    prop.location=socket.location.copy()
    bpy.context.view_layer.update()
    sustain(s,hand,data,prop,socket,holder=holder,beats=(1,3,4,9,15))
    for frame in range(4,10):
        s.frame_set(frame)
        point=hand.pose.bones[guard+'2'].head + orientation(hand,data,guard)@Vector(finger_pad(data,guard))
        assert isclose((point-socket.location).length, (.063**2+.013**2)**.5,abs_tol=1e-5)
        assert (prop.location-socket.location).length<1e-5
        for side in 'RL':
            a,e,w=(hand.pose.bones[side+str(i)] for i in range(3))
            assert max((a.tail-e.head).length,(e.tail-w.head).length)<1e-5


def cut():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    socket=empty('Socket')
    bpy.ops.object.camera_add(location=(0,-2,0))
    cam=scene.camera=bpy.context.object
    cam.rotation_mode='QUATERNION'
    cam.rotation_quaternion=(-cam.location).to_track_quat('-Z','Y')
    bpy.ops.mesh.primitive_cube_add(size=.20,location=(0,-1,0))
    block=bpy.context.object
    for f, x in ((2, -.5), (3, .5)):
        block.location.x = x
        block.keyframe_insert("location", frame=f)
    times = take_samples(2, 3, 3)
    angle=clear_insert(scene,cam,socket,[],[block],times,margin=.02)
    assert 0<abs(angle)<20
    for f in times:
        set_source_time(scene, f)
        x,y,z=cam.matrix_world.inverted()@socket.location
        assert abs(x)+abs(y)<1e-5 and abs(z+2)<1e-5


def detail():
    from bpy_extras.object_utils import world_to_camera_view
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    bpy.ops.object.camera_add(location=(0, -2, .1))
    cam = s.camera = bpy.context.object
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = (-cam.location).to_track_quat('-Z', 'Y')
    cam.data.shift_x, cam.data.shift_y = .16, -.07
    bpy.ops.mesh.primitive_cube_add(size=1)
    item = bpy.context.object
    item.scale = (1.4, .3, 1)
    bpy.context.view_layer.update()
    anchor, poses = surface_insert(s, cam, item, [-12, 0, 12])
    assert anchor.x > .1 and abs(anchor.y + .15) < 1e-5
    assert (cam.location - poses[1].translation).length < 1e-5
    for pose in poses:
        cam.matrix_world = pose
        bpy.context.view_layer.update()
        uv = world_to_camera_view(s, cam, anchor)
        assert abs(uv.x - .5) + abs(uv.y - .5) < 1e-5
    for angle in (180, float("nan")):
        try:
            surface_insert(s, cam, item, [angle])
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid or occluded angle accepted")


crossing()
camera_clock()
detail()
exercise('L')
exercise('R')
cut()
print('Both grips, moving contact, limb continuity and shared camera orbit passed.')
