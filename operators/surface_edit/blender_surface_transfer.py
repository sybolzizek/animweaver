"""Transport native mesh details through a corresponding 3D surface edit."""

import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree


def transfer_details(source_vertices, target_vertices, triangles, objects):
    """Preserve barycentric location and signed local-frame clearance.

    Surfaces use world coordinates and identical vertex/triangle correspondence.
    Nearest-surface correspondence is explicit; this does not infer anatomy.
    Objects receive private mesh copies. Shape keys must first be baked/remapped.
    """
    source = [Vector(point) for point in source_vertices]
    target = [Vector(point) for point in target_vertices]
    triangles = [tuple(map(int, triangle)) for triangle in triangles]
    if len(source) != len(target) or any(
        len(t) != 3 or min(t) < 0 or max(t) >= len(source) for t in triangles
    ):
        raise ValueError(
            "Surface transfer requires corresponding vertices and valid triangles"
        )
    if (
        not source
        or not triangles
        or not np.isfinite(np.array(source)).all()
        or not np.isfinite(np.array(target)).all()
    ):
        raise ValueError("Surface coordinates must be nonempty and finite")
    for obj in objects:
        if obj.type != "MESH" or obj.data.shape_keys:
            raise ValueError("Details require static native meshes")
    tree = BVHTree.FromPolygons(source, triangles, all_triangles=True)
    frames = []
    for ids in triangles:
        a, b, c = [source[i] for i in ids]
        x, y, z = [target[i] for i in ids]
        normal = (b - a).cross(c - a)
        new_normal = (y - x).cross(z - x)
        if normal.length < 1e-12 or new_normal.length < 1e-12:
            frames.append(None)
            continue
        u = (b - a).normalized()
        n = normal.normalized()
        new_u = (y - x).normalized()
        new_n = new_normal.normalized()
        old_frame = Matrix((u, n.cross(u), n)).transposed()
        new_frame = Matrix((new_u, new_n.cross(new_u), new_n)).transposed()
        frames.append((new_frame @ old_frame.transposed(), a, b, c, x, y, z))
    report = {}
    for obj in objects:
        data = obj.data.copy()
        inverse = obj.matrix_world.inverted()
        misses = 0
        for vertex in data.vertices:
            point = obj.matrix_world @ vertex.co
            hit = tree.find_nearest(point)
            frame = frames[hit[2]] if hit[0] is not None else None
            if frame is None:
                misses += 1
                continue
            rotation, a, b, c, x, y, z = frame
            v0, v1, v2 = b - a, c - a, hit[0] - a
            d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
            denominator = d00 * d11 - d01 * d01
            if abs(denominator) < 1e-24:
                misses += 1
                continue
            beta = (d11 * v2.dot(v0) - d01 * v2.dot(v1)) / denominator
            gamma = (d00 * v2.dot(v1) - d01 * v2.dot(v0)) / denominator
            vertex.co = inverse @ (
                x * (1 - beta - gamma)
                + y * beta
                + z * gamma
                + rotation @ (point - hit[0])
            )
        data.update()
        obj.data = data
        report[obj.name] = {"vertices": len(data.vertices), "misses": misses}
    return report

def attach_strands(source_vertices,target_vertices,triangles,objects):
    """Transport strand roots with constant per-strand translation in world space with native mesh binding."""
    import bpy
    report={}
    for obj in objects:
        if obj.type!='CURVES':
            raise ValueError('expected hair curves')
        data=obj.data
        pos=data.attributes['position'].data
        x=np.empty((len(pos),3),'f')
        pos.foreach_get('vector',x.ravel())
        starts=np.array([c.first_point_index for c in data.curves])
        if not len(starts):
            continue
        lengths=np.diff(np.r_[starts,len(x)])
        mesh=bpy.data.meshes.new('Temporary root binding')
        proxy=bpy.data.objects.new('Root binding',mesh)
        try:
            mesh.from_pydata([obj.matrix_world@Vector(v) for v in x[starts]],[],[])
            mesh.update()
            report[obj.name]=transfer_details(source_vertices,target_vertices,triangles,[proxy])[proxy.name]
            inv=obj.matrix_world.inverted()
            moved=np.array([inv@v.co for v in proxy.data.vertices])
            x+=np.repeat(moved-x[starts],lengths,axis=0)
            pos.foreach_set('vector',x.ravel())
            data.update_tag()
        finally:
            copied=proxy.data
            bpy.data.objects.remove(proxy,do_unlink=True)
            if copied!=mesh:
                bpy.data.meshes.remove(copied)
            bpy.data.meshes.remove(mesh)
    return report
