"""Blender regression for a held prop on a moving contact and a blocked insert."""
from math import isclose
import bpy
import numpy as np
from mathutils import Vector, Quaternion
from operators.contact_dock import orientation
from operators.hand_reach import rig_for
from operators.sheltered_contact import sustain, finger_pad
from operators.contact_view import clear_insert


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
    angle=clear_insert(scene,cam,socket,[],[block],range(2,5),margin=.02)
    assert 0<abs(angle)<20
    for f in range(2,5):
        scene.frame_set(f)
        x,y,z=cam.matrix_world.inverted()@socket.location
        assert abs(x)+abs(y)<1e-5 and abs(z+2)<1e-5


exercise('L')
exercise('R')
cut()
print('Both grips, moving contact, limb continuity and shared camera orbit passed.')


