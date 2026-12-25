"""Camera moves about a contact or a visible point on an evaluated surface."""
import math
from .shot_clock import key_times, set_source_time


def _around(frozen, center, angle):
    from mathutils import Matrix

    return (Matrix.Translation(center) @ Matrix.Rotation(math.radians(angle), 4, "Z")
            @ Matrix.Translation(-center) @ frozen)


def surface_insert(scene, camera, surface, angles):
    """Return a fixed surface anchor and world-space views for a held detail.

    Angles are absolute degrees around world up, relative to the initial view.
    Use the center of the actual film gate, including lens shift. Require the
    evaluated mesh to remain in view at the anchor in every requested pose.
    This checks self-occlusion only. The caller controls focus and other props.
    """
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    angles = tuple(angles)
    if not angles or not all(map(math.isfinite, angles)):
        raise ValueError("Expected finite orbit angles")
    if camera.data.type != "PERSP" or surface.type != "MESH":
        raise ValueError("Expected a perspective camera and a mesh")
    dg = bpy.context.evaluated_depsgraph_get()
    cam = camera.evaluated_get(dg)
    frozen = cam.matrix_world.copy()
    matrix = surface.evaluated_get(dg).matrix_world.copy()
    inverse = matrix.inverted()
    tree = BVHTree.FromObject(surface, dg)
    center = sum(cam.data.view_frame(scene=scene), Vector()) / 4

    def hit(view):
        origin = inverse @ view.translation
        ray = inverse.to_3x3() @ (view.to_quaternion() @ center)
        point = tree.ray_cast(origin, ray.normalized())[0]
        if point is None:
            raise ValueError("Camera center misses the target surface")
        return matrix @ point

    anchor = hit(frozen)
    depth = -(frozen.normalized().inverted() @ anchor).z
    if not cam.data.clip_start < depth < cam.data.clip_end:
        raise ValueError("Surface anchor outside camera clipping range")
    poses = tuple(_around(frozen, anchor, angle) for angle in angles)
    for angle, pose in zip(angles, poses):
        if (hit(pose) - anchor).length > max(1e-6, depth * 1e-4):
            raise ValueError(f"Surface anchor occluded at {angle:g} degrees")
    return anchor, poses


def clear_insert(scene, camera, socket, sources, occluders, frames, *,
                 margin=.009, max_orbit=42, increments=2):
    """Orbit around the socket without changing its image position or focus.
    Search one offset for a whole cut, testing a disk along the effect at each
    exposure. Only unobstructed rays before the target count. Scene units in m.
    Fractional exposures are allowed if distinct camera keys stay >0.01 frames apart.
    """
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    frames = key_times(frames, (camera, ('location', 'rotation_quaternion')))
    if not occluders or increments < 1 or margin < 0 or max_orbit < 0:
        raise ValueError('Invalid contact insert or margin')
    if camera.rotation_mode != 'QUATERNION' or camera.constraints:
        raise ValueError('Bake the camera first')
    offsets = {v for t in range(0,max_orbit+1,increments) for v in (-t,t)}
    poses = {}
    for f in frames:
        set_source_time(scene, f)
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
        def visible(view):
            x,y = (view.to_3x3().col[i].normalized()*margin for i in (0,1))
            probes = [Vector()]+[x*math.cos(a*math.pi/4)+y*math.sin(a*math.pi/4) for a in range(8)]
            return all(open_ray(view.translation,p+dp) for p in samples for dp in probes)
        poses[f] = {v:view for v in offsets if visible(view := _around(frozen,center,v))}
        offsets.intersection_update(poses[f])
        if not offsets:
            raise ValueError(('No continuously visible insert',f))
    selected = min(offsets,key=lambda v:(abs(v),v))
    for f,views in poses.items():
        set_source_time(scene, f)
        old = camera.rotation_quaternion.copy()
        camera.matrix_world = views[selected]
        camera.rotation_quaternion.make_compatible(old)
        for key in ('location','rotation_quaternion'):
            camera.keyframe_insert(key,frame=f)
        bpy.context.view_layer.update()
        if (camera.matrix_world.translation-views[selected].translation).length>.0001:
            raise ValueError(('Driven camera',f))
    return selected
