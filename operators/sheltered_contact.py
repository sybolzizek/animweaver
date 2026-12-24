"""Bilateral contact at a moving socket. Preserve a grip and cup with the free hand."""
from math import atan2
import numpy as np
from .held_response import fraction


def finger_pad(data, side, digit=1):
    """Palm-local centroid of the terminal skin weights, including authored curl."""
    weights = np.asarray(data[side+'finger'][digit, -1], dtype=float).clip(0)**3
    if not np.isfinite(weights).all() or not weights.any():
        raise ValueError('Unweighted or invalid guard pad')
    pad = np.average(data['rest'], axis=0, weights=weights)
    return (pad - data[side+'joints'][2]) @ data[side+'basis']


def _pole(w, a, anchor, live, u):
    """Transport each endpoint bend plane before blending around the reach axis."""
    from mathutils import Quaternion
    axis = (w-a).normalized()
    def bend(p):
        origin, elbow, hand = p[:3]
        offset = (hand-origin).rotation_difference(axis) @ (elbow-origin)
        return (offset-axis*offset.dot(axis)).normalized()
    first, last = bend(anchor), bend(live)
    angle = atan2(axis.dot(first.cross(last)), first.dot(last))
    return Quaternion(axis, angle*u) @ first


def sustain(scene, rig, data, prop, socket, *, holder, beats, clearance=.063,
            depth=.80, rim=.013, follow=.42, digit=1, shapes=(), lag=2):
    """Beats: approach, shield arrival, seated grip sample, end hold, return.
    Units are metres with a uniformly scaled rig. The dominant grasp is sampled
    once. Both palms move relative to the same animated target. Preserve the
    incoming/outgoing performance and blend successively into the free poses.
    """
    import bpy
    from mathutils import Quaternion, Vector
    from .contact_dock import orientation, GraspTransfer
    from .hand_reach import pose

    start, cup, lock, end, rest = beats
    if not start < cup < lock <= end < end+lag < rest-lag or holder not in ('R','L'):
        raise ValueError('Invalid sides or contact beats')
    shapes = tuple(shapes)
    if not 0 <= follow <= 1 or clearance <= 0:
        raise ValueError('Check angular compliance and guard radius')
    shield = 'L' if holder == 'R' else 'R'
    pad = Vector(finger_pad(data, shield, digit))
    captured = {}
    for f in range(start,rest+1):
        scene.frame_set(f)
        # Pin the unmodified boundary keys before the first solve. A sparse
        # source action otherwise interpolates back from newly inserted poses.
        for side,ends in ((holder,(lock,rest-lag)), (shield,(start,rest))):
            if f in ends:
                for i in range(3):
                    bone = rig.pose.bones[side+str(i)]
                    for path in ('location','rotation_quaternion','scale'):
                        bone.keyframe_insert(path,frame=f)
                if side == holder:
                    for path in ('location','rotation_quaternion'):
                        prop.keyframe_insert(path,frame=f)
        hands = {}
        for side in (holder,shield):
            bones = [rig.pose.bones[side+str(i)] for i in range(3)]
            hands[side] = (*(b.head.copy() for b in bones), orientation(rig,data,side),
                           tuple(b.scale.y for b in bones[:2]))
        captured[f] = hands, rig.matrix_world.inverted() @ socket.matrix_world, [k.value for k in shapes]
    scene.frame_set(lock)
    grip = GraspTransfer(rig,data,holder,prop)
    ref, pivot, held = captured[lock]
    size = rig.matrix_world.to_scale()
    if max(size)-min(size) > 1e-5:
        raise ValueError('Non-uniform rig scale')
    up = rig.matrix_world.to_quaternion().inverted() @ Vector((0,0,1))
    outer = ref[shield][0]-ref[holder][0]
    outer = (outer - up*outer.dot(up)).normalized()
    front = outer.cross(up) * (1 if shield=='L' else -1)
    radius = (outer + front*depth).normalized()*clearance + up*rim
    lift = Quaternion((1,0,0),.13 if shield=='L' else -.13) @ Quaternion((0,1,0),-.08)
    aim = {shield:ref[shield][3] @ lift, holder:ref[holder][3]}
    offset = {shield:radius/size.x-aim[shield]@pad, holder:ref[holder][2]-pivot.translation}
    trace = {}
    for f,(live,station,values) in captured.items():
        scene.frame_set(f)
        turn = Quaternion().slerp(station.to_quaternion() @ pivot.to_quaternion().inverted(),follow)
        for side in (holder,shield):
            if side==holder and f<=lock:
                continue
            a,e0,w0,q0,stretch = live[side]
            opening,finish = ((end,rest-lag) if side==holder else (end+lag,rest))
            if f>=finish or f==start:
                continue
            u = 1-fraction(f,start,cup) if f<cup else fraction(f,opening,finish)
            arch = 4*u*(1-u) if f>opening else 0.
            w = (station.translation+turn@offset[side]).lerp(w0,u)
            reach = sum(x*y for x,y in zip(np.linalg.norm(np.diff(data[side+'joints'],axis=0),axis=1),stretch))
            lateral = outer if side==shield else -outer
            w += (front*.35+lateral*.095)*(arch*reach)
            if (w-a).length > reach*.999:
                if not arch:
                    raise ValueError(('Socket unreachable',side,f))
                w = a + (w-a).normalized()*(reach*.999)
            pole = _pole(w,a,ref[side],live[side],u)
            palm = (turn@aim[side]).slerp(q0,u)
            if arch:
                e = pose(rig,data,side,None,w,pole,palm,origin=a,stretch=stretch)
                align = (palm@Vector((1,0,0))).rotation_difference(w-e)
                palm = Quaternion().slerp(align,.68*arch) @ palm
            pose(rig,data,side,f,w,pole,palm,origin=a,stretch=stretch)
        for key,v,goal in zip(shapes,values,held):
            weight = fraction(f,start,cup)*(1-fraction(f,end,rest))
            key.value = v+(goal-v)*weight
            key.keyframe_insert('value',frame=f)
        bpy.context.view_layer.update()
        if lock<f<rest-lag:
            grip.seat_prop(f)
        hand = rig.pose.bones[shield+'2'].head + orientation(rig,data,shield)@pad
        trace[f] = float((hand-station.translation).length * size.x)
    return trace


def sustain_light(scene, objects, light, *, sample, first, fade, out, flicker):
    """Hold the captured practical and its source meshes, then snuff in sync."""
    if not sample < first <= fade < out:
        raise ValueError('Invalid light beats')
    scene.frame_set(sample)
    scales = [o.scale.copy() for o in objects]
    power = light.energy
    for f in range(first,out+1):
        weight = 1-fraction(f,fade,out)
        mod = flicker(f)/flicker(sample)
        for o,scale in zip(objects,scales):
            o.scale = scale*max(.001,weight)
            o.scale.z *= mod
            o.keyframe_insert('scale',frame=f)
        light.energy = power*weight*mod
        light.keyframe_insert('energy',frame=f)

