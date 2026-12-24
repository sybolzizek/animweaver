"""Neutral neck continuity preview. Work on evaluated copies, never on the rig."""
import numpy as np


def narrow_section(p,faces,limits):
    """Find minimum two-axis span inside the neck joint interval, Z up."""
    edges=np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),1),axis=0)
    a,b=p[edges].transpose(1,0,2)
    samples=[]
    for z in np.linspace(*sorted(limits),96):
        crossing=(a[:,2]>z)!=(b[:,2]>z)
        if crossing.sum()<8:continue
        start=a[crossing]
        delta=b[crossing]-start
        ring=start+delta*((z-start[:,2])/delta[:,2])[:,None]
        samples.append((np.linalg.norm(np.ptp(ring[:,:2],axis=0)),z))
    if not samples:raise ValueError('No neck inside the joint interval')
    return min(samples)


def weld(head,body,span,z):
    import bpy,bmesh
    dg=bpy.context.evaluated_depsgraph_get()
    bm=bmesh.new()
    half=span*.03
    def cut(obj,plane,lower,offset):
        data=bpy.data.meshes.new_from_object(obj.evaluated_get(dg),depsgraph=dg,preserve_all_data_layers=True)
        tmp=bmesh.new()
        tmp.from_mesh(data)
        bmesh.ops.delete(tmp,geom=[v for v in tmp.verts if not v.link_faces],context='VERTS')
        bmesh.ops.bisect_plane(tmp,geom=[*tmp.verts,*tmp.edges,*tmp.faces],
            plane_co=(0,0,plane),plane_no=(0,0,1),clear_inner=lower,clear_outer=not lower,dist=1.e-6)
        for face in tmp.faces:face.material_index+=offset
        tmp.to_mesh(data);tmp.free()
        bm.from_mesh(data)
        bpy.data.meshes.remove(data)
    cut(head,z+half,True,0)
    idx=len(head.data.materials)
    cut(body,z-half,False,idx)
    rings=[e for e in bm.edges if e.is_boundary and
           all(abs(abs(v.co.z-z)-half)<1.e-5 for v in e.verts)]
    if not rings:raise ValueError('Missing cut rings')
    result=bmesh.ops.bridge_loops(bm,edges=rings)
    if not result['faces'] or any(e.is_boundary for e in rings):
        raise ValueError('Open seam. Check common rest space and section limits')
    for face in result['faces']:
        face.material_index=idx
        face.smooth=True
    seam=list({v for f in result['faces'] for v in f.verts})
    # Geodesic distance to the actual cut, including irregular ring spacing.
    # A level-based mask would also discolor the tip of the chin.
    import heapq
    bm.verts.index_update()
    distances=np.full(len(bm.verts),np.inf)
    queue=[]
    for v in seam:
        distances[v.index]=0
        heapq.heappush(queue,(0,v.index,v))
    width=span*.14
    while queue:
        cost,i,v=heapq.heappop(queue)
        if cost>distances[i]:continue
        for edge in v.link_edges:
            neighbor=edge.other_vert(v)
            distance=cost+edge.calc_length()
            j=neighbor.index
            if distance<width and distance<distances[j]:
                distances[j]=distance
                heapq.heappush(queue,(distance,j,neighbor))
    for _ in range(4):
        bmesh.ops.smooth_vert(bm,verts=seam,factor=.4,use_axis_x=True,use_axis_y=True,use_axis_z=True)
    data=bpy.data.meshes.new('Joined study')
    for m in [*head.data.materials,*body.data.materials]:data.materials.append(m)
    bm.to_mesh(data);bm.free();data.update()
    # Carry lower skin albedo into the neck through a rest-space distance band.
    skin=data.materials[0].copy()
    data.materials[0]=skin
    target=body.data.materials[0].node_tree.nodes.get('Principled BSDF')
    tree=skin.node_tree
    base=tree.nodes.get('Principled BSDF').inputs['Base Color']
    if not base.is_linked or target.inputs['Base Color'].is_linked:
        raise ValueError('Expected textured face and constant body albedo')
    tint=target.inputs['Base Color'].default_value
    attr=data.attributes.new('Socket blend','FLOAT','POINT')
    t=np.clip(1-distances/width,0,1)
    attr.data.foreach_set('value',np.ascontiguousarray(t*t*(3-2*t),'f'))
    node=tree.nodes.new('ShaderNodeAttribute');node.attribute_name=attr.name
    mix=tree.nodes.new('ShaderNodeMixRGB')
    mix.name='Socket transition'
    mix.inputs[2].default_value=tint
    tree.links.new(node.outputs['Fac'],mix.inputs[0])
    tree.links.new(base.links[0].from_socket,mix.inputs[1])
    tree.links.new(mix.outputs[0],base)
    joined=bpy.data.objects.new('Neutral | continuous surface',data)
    bpy.context.scene.collection.objects.link(joined)
    return joined

