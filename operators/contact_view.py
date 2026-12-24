"""Find one continuous viewing angle for a held contact visible through a grasp."""
import math


def clear_insert(scene, camera, socket, sources, occluders, frames, *,
                 margin=.009, max_orbit=42, increments=2):
    """Orbit around the socket without changing its image position or focus.
    Search one offset for a whole cut, testing a disk along the effect at each
    exposure. Only unobstructed rays before the target count. Scene units in m.
    """
    import bpy
    from mathutils import Vector, Matrix
    from mathutils.bvhtree import BVHTree
    frames = tuple(frames)
    if not frames or not occluders or increments < 1 or margin < 0 or max_orbit < 0:
        raise ValueError('Invalid contact insert or margin')
    if camera.rotation_mode != 'QUATERNION' or camera.constraints:
        raise ValueError('Bake the camera first')
    offsets = {v for t in range(0,max_orbit+1,increments) for v in (-t,t)}
    poses = {}
    for f in frames:
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        frozen = camera.evaluated_get(dg).matrix_world.copy()
        center = socket.matrix_world.translation.copy()
        samples = [center]+[src.matrix_world.translation.copy() for src in sources]
        samples.extend(center.lerp(p,.5) for p in samples[1:])
        meshes = [(o.matrix_world.inverted(),BVHTree.FromObject(o,dg)) for o in occluders]
        def open_ray(eye, target):
            for inv,tree in meshes:
                a,b = inv@eye, inv@target
                if tree.ray_cast(a,b-a,(b-a).length)[0] is not None:
                    return False
            return True
        def orbit(v):
            return Matrix.Translation(center) @ Matrix.Rotation(math.radians(v),4,'Z') @ Matrix.Translation(-center) @ frozen
        def visible(view):
            x,y = (view.to_3x3().col[i].normalized()*margin for i in (0,1))
            probes = [Vector()]+[x*math.cos(a*math.pi/4)+y*math.sin(a*math.pi/4) for a in range(8)]
            return all(open_ray(view.translation,p+dp) for p in samples for dp in probes)
        poses[f] = {v:orbit(v) for v in offsets if visible(orbit(v))}
        offsets.intersection_update(poses[f])
        if not offsets:
            raise ValueError(('No continuously visible insert',f))
    selected = min(offsets,key=lambda v:(abs(v),v))
    for f,views in poses.items():
        scene.frame_set(f)
        old = camera.rotation_quaternion.copy()
        camera.matrix_world = views[selected]
        camera.rotation_quaternion.make_compatible(old)
        for key in ('location','rotation_quaternion'):
            camera.keyframe_insert(key,frame=f)
        bpy.context.view_layer.update()
        if (camera.matrix_world.translation-views[selected].translation).length>.0001:
            raise ValueError(('Driven camera',f))
    return selected

