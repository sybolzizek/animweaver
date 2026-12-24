"""Blender Curves contact for hanging locks and moving garment surfaces."""
import bpy
import numpy as np


def envelope(objects, space, bounds, *, resolution=(81,68), name='Garment support'):
    """Sample the upper envelope in the common rest space of rigid supports.

    bounds is ((xmin,ymin,zmin),(xmax,ymax,zmax)). The z range excludes
    neck/arm geometry outside the intended contact region. Meshes may have
    arbitrary local transforms. Rebuild after changing the underlying fit.
    """
    from mathutils.bvhtree import BVHTree
    lo,hi=np.asarray(bounds,float)
    nx,ny=resolution
    if not objects or np.any(hi<=lo) or min(nx,ny)<3:
        raise ValueError('Need support meshes, ordered bounds and at least 3x3 samples')
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    inv=space.matrix_world.inverted()
    trees=[]
    for obj in objects:
        ev=obj.evaluated_get(deps)
        mesh=ev.to_mesh()
        try:
            mesh.transform(inv @ ev.matrix_world)
            trees.append(BVHTree.FromPolygons([v.co.copy() for v in mesh.vertices],
                                              [p.vertices[:] for p in mesh.polygons]))
        finally:
            ev.to_mesh_clear()
    x,y=np.meshgrid(np.linspace(lo[0],hi[0],nx),np.linspace(lo[1],hi[1],ny))
    z=np.full(x.shape,lo[2])
    for j,i in np.ndindex(z.shape):
        for tree in trees:
            point=tree.ray_cast((x[j,i],y[j,i],hi[2]),(0,0,-1),hi[2]-lo[2])[0]
            if point is not None:z[j,i]=max(z[j,i],point.z)
    if z.max()==lo[2]:raise ValueError('No garment inside support bounds')
    for _ in range(3):
        z[1:-1,1:-1]=(4*z[1:-1,1:-1]+z[:-2,1:-1]+z[2:,1:-1]+z[1:-1,:-2]+z[1:-1,2:])/8
    faces=[(k,k+1,k+nx+1,k+nx) for k in range(nx*(ny-1)) if k%nx<nx-1]
    data=bpy.data.meshes.new(name)
    data.from_pydata(np.stack([x,y,z],-1).reshape(-1,3),[],faces)
    data.update()
    ob=bpy.data.objects.new(name,data)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent=space
    ob.hide_render=True
    ob.display_type='WIRE'
    ob.hide_set(True)
    return ob


def support(hair, collider, *, reach=.65, gap=.018, axis=(0,0,-1)):
    """Raycast along a local fall direction, after any inertia modifiers.
    Use a top-facing mesh with the neck interior excluded. Units are hair local.
    """
    axis=np.asarray(axis,float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1.e-6:
        raise ValueError('Fall direction must be nonzero')
    axis=axis/np.linalg.norm(axis)
    if hair.type!='CURVES' or collider.type!='MESH' or not 0<gap<reach:
        raise ValueError('Expected Curves, support mesh and 0 < gap < reach')
    g=bpy.data.node_groups.new('Drape over '+collider.name,'GeometryNodeTree')
    for io in ('INPUT','OUTPUT'):
        g.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
    def node(kind,x,y):
        n=g.nodes.new(kind)
        n.location=(x,y)
        return n
    link=g.links.new
    geo=node('NodeGroupInput',-880,410)
    out=node('NodeGroupOutput',970,410)
    info=node('GeometryNodeObjectInfo',-850,90)
    info.transform_space='RELATIVE'
    info.inputs['Object'].default_value=collider
    pos=node('GeometryNodeInputPosition',-880,-220)
    offset=node('ShaderNodeVectorMath',-620,-180)
    offset.operation='ADD'
    offset.inputs[1].default_value=tuple(-reach*v for v in axis)
    link(pos.outputs[0],offset.inputs[0])
    ray=node('GeometryNodeRaycast',-390,80)
    link(info.outputs['Geometry'],ray.inputs['Target Geometry'])
    link(offset.outputs[0],ray.inputs['Source Position'])
    ray.inputs['Ray Direction'].default_value=axis
    ray.inputs['Ray Length'].default_value=reach+gap
    # Deflect along the downslope tangent, keeping tips from piling up at a point.
    sub=node('ShaderNodeMath',-145,-250)
    sub.operation='SUBTRACT'
    sub.inputs[0].default_value=reach+gap
    link(ray.outputs['Hit Distance'],sub.inputs[1])
    n=node('ShaderNodeVectorMath',70,-100)
    n.operation='SCALE'
    link(ray.outputs['Hit Normal'],n.inputs[0])
    link(sub.outputs[0],n.inputs['Scale'])
    add=node('ShaderNodeVectorMath',320,90)
    add.operation='ADD'
    link(ray.outputs['Hit Position'],add.inputs[0])
    link(n.outputs[0],add.inputs[1])
    proj=node('ShaderNodeVectorMath',320,-210)
    proj.operation='PROJECT'
    link(n.outputs[0],proj.inputs[0])
    proj.inputs[1].default_value=axis
    mix=node('ShaderNodeVectorMath',520,0)
    mix.operation='MULTIPLY_ADD'
    link(proj.outputs[0],mix.inputs[0])
    mix.inputs[1].default_value=(-1.,)*3
    link(add.outputs[0],mix.inputs[2])
    put=node('GeometryNodeSetPosition',750,410)
    put.inputs['Offset'].default_value=tuple(-axis*gap)
    link(geo.outputs[0],put.inputs['Geometry'])
    link(ray.outputs['Is Hit'],put.inputs['Selection'])
    link(mix.outputs[0],put.inputs['Position'])
    link(put.outputs['Geometry'],out.inputs[0])
    hair.modifiers.new('Surface support','NODES').node_group=g
    return g

