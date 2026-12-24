"""Keep authored rigid features intact while transferring neck weights."""

import numpy as np


def protect(weights, region, target, *, fade=(0.16, 0.68)):
    w = np.asarray(weights, float)
    a, b = fade
    r = np.asarray(region, float)
    if (
        not 0 <= a < b <= 1
        or w.ndim != 2
        or not 0 <= target < w.shape[1]
        or r.shape != (len(w),)
        or not np.isfinite(w).all()
        or not np.isfinite(r).all()
        or (w < 0).any()
    ):
        raise ValueError("invalid protection field")
    u = np.clip((r - a) / (b - a), 0, 1)
    u = u * u * (3 - 2 * u)
    out = w * (1 - u[:, None])
    out[:, target] += w.sum(1) * u
    return out


def bind(obj, bones, regions, target, **kwargs):
    indices = [obj.vertex_groups[k].index for k in [*bones, *regions]]
    columns = {j: i for i, j in enumerate(indices)}
    mat = np.zeros((len(obj.data.vertices), len(indices)))
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in columns:
                mat[v.index, columns[g.group]] = g.weight
    old = mat[:, : len(bones)]
    new = protect(old, mat[:, len(bones) :].max(1), bones.index(target), **kwargs)
    for j, k in enumerate(bones):
        g = obj.vertex_groups[k]
        changed = np.flatnonzero(abs(new[:, j] - old[:, j]) > 1e-7)
        for i in changed:
            g.add([int(i)], float(new[i, j]), "REPLACE")
    return np.count_nonzero(abs(new - old).max(1) > 1e-7)

def transition_guard(obj, *, source='Torso', moving='Neck', rigid='Jaw',
                     seam='Socket blend', distance=.046):
    """Limit how fast a stationary weight can rise below a moving feature.

    A narrow horizontal weld can pass within millimetres of the underside of
    the jaw. Spread the handoff down the connected surface. Never transfer
    weight to or from the jaw, eyelids, tongue, lips or the limb rig.
    Only torso and neck columns change. Distances in world units.
    """
    from .surface_fields import edge_distance,field_range
    if not distance>0 or len({source,moving,rigid})!=3:
        raise ValueError('Expected three bones and positive propagation radius')
    me=obj.data
    band=np.empty(len(me.vertices),'f')
    me.attributes[seam].data.foreach_get('value',band)
    ids=[obj.vertex_groups[k].index for k in (source,moving,rigid)]
    columns={j:i for i,j in enumerate(ids)}
    weights=np.zeros((len(me.vertices),3))
    for v in me.vertices:
        for g in v.groups:
            j=columns.get(g.group)
            if j is not None:weights[v.index,j]=g.weight
    fixed,neck,jaw=weights.T
    anchors=np.flatnonzero((jaw>.63)&(band>.01))
    if not len(anchors):return 0
    p=np.empty((len(me.vertices),3),'f')
    me.vertices.foreach_get('co',p.ravel())
    p=p@np.asarray(obj.matrix_world.to_3x3()).T
    edges=np.empty((len(me.edges),2),'i')
    me.edges.foreach_get('vertices',edges.ravel())
    # Restrict the graph before running Dijkstra. Vertices outside a metric
    # bounding box cannot be reached in the specified geodesic radius.
    valid=np.all((p>=p[anchors].min(0)-distance)&(p<=p[anchors].max(0)+distance),1)
    edges=edges[valid[edges].all(1)]
    d=edge_distance(p,edges,anchors)
    d=np.clip(d,0,distance)
    i,j=edges.T
    lengths=np.maximum(np.linalg.norm(p[i]-p[j],axis=1),1e-6)
    ends=np.r_[i,j]
    inv=1./np.r_[lengths,lengths]
    denom=np.maximum(1.,np.bincount(ends,inv,minlength=len(d)))
    # Smooth shortest-path ridges while never changing the support set.
    smooth=d.copy()
    region=(d>0)&(d<distance)
    for _ in range(8):
        avg=np.bincount(ends,np.r_[smooth[j],smooth[i]]*inv,minlength=len(d))/denom
        smooth[region]=.45*smooth[region]+.55*avg[region]
    cap=.048+.952*field_range(smooth,0,distance)
    change=np.maximum(0.,fixed-cap)
    for name in ('lids','lips','eyeballs','brows'):
        if name in obj.vertex_groups:
            key=obj.vertex_groups[name].index
            for idx in np.flatnonzero(change>0):
                if any(g.group==key and g.weight>.01 for g in me.vertices[int(idx)].groups):
                    change[idx]=0
    chosen=np.flatnonzero(change>1e-6)
    for k in chosen:
        obj.vertex_groups[source].add([int(k)],float(fixed[k]-change[k]),'REPLACE')
        obj.vertex_groups[moving].add([int(k)],float(neck[k]+change[k]),'REPLACE')
    me.update()
    return len(chosen)


def seam_corrective(obj, *, seam="Socket blend", gap=.025, max_motion=.0018):
    """Optional, removable corrective shape for one photographed joint pose.

    Only for small joint rotations and a topology-preserving armature stack.
    Resolve small folds by projecting signed areas onto positive half-spaces.
    Measure the armature Jacobian instead of assuming a world-space offset
    will remain the same after the two skinning passes.
    """
    import bpy
    if not 0<gap<1 or max_motion<=0:raise ValueError('Invalid correction limits')
    if any(m.show_viewport and m.type!='ARMATURE' for m in obj.modifiers):
        raise ValueError('Requires a vertex-local deformation stack')
    mesh=obj.data
    keys=mesh.shape_keys
    if not keys or not keys.use_relative:raise ValueError('Requires relative shape keys')
    scale=obj.matrix_world.to_scale()
    if min(scale)<=0 or max(scale)/min(scale)>1.0001:raise ValueError('Uniform scale required')
    def positions(data):
        p=np.empty((len(mesh.vertices),3),'f')
        data.foreach_get('co',p.ravel())
        return p.astype(float)
    def result():
        bpy.context.view_layer.update()
        ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        if len(ev.data.vertices)!=len(mesh.vertices):raise ValueError('Topology changed')
        return positions(ev.data.vertices)
    ref=positions(keys.reference_key.data)
    zone=np.empty(len(ref),'f')
    mesh.attributes[seam].data.foreach_get('value',zone)
    mesh.calc_loop_triangles()
    tri=np.empty((len(mesh.loop_triangles),3),'i')
    mesh.loop_triangles.foreach_get('vertices',tri.ravel())
    # Include the incident ring to prevent a fold migrating past the edge.
    active=zone>.025
    f=tri[active[tri].any(1)]
    x=result()
    a,b,c=ref[f].transpose(1,0,2)
    area=np.cross(b-a,c-a)
    size=np.linalg.norm(area,axis=1).clip(1.e-12)
    normal=area/size[:,None]
    def ratios(p):
        a,b,c=p[f].transpose(1,0,2)
        return (normal*np.cross(b-a,c-a)).sum(1)/size
    start=ratios(x)
    if start.min()>=0:return None
    moved=x.copy()
    best=(int((start<0).sum()),float(np.maximum(gap-start,0).sum()))
    best_pos=x
    for _ in range(110):
        h=ratios(moved)
        ii=np.flatnonzero(h<gap)
        if not len(ii):break
        ids=f[ii]
        xyz=moved[ids]
        grad=np.cross(np.roll(xyz,-1,axis=1)-np.roll(xyz,1,axis=1),normal[ii,None,:])
        grad*=active[ids,None]
        target=(gap-h[ii])*size[ii]/np.maximum(1.e-15,(grad**2).sum((1,2)))
        chosen,reverse=np.unique(ids.ravel(),return_inverse=True)
        delta=np.zeros((len(chosen),3))
        np.add.at(delta,reverse.ravel(),(target[:,None,None]*grad).reshape(-1,3))
        step=(moved[chosen]-x[chosen])+.93*delta/np.bincount(reverse.ravel())[:,None]
        radius=np.linalg.norm(step,axis=1)*scale.x
        moved[chosen]=x[chosen]+step/np.maximum(1,radius[:,None]/max_motion)
        h=ratios(moved)
        score=(int((h<0).sum()),float(np.maximum(gap-h,0).sum()))
        if score<best:
            best=score
            best_pos=moved.copy()
        if not best[0] and h.min()>=.5*gap:break
    sel=np.flatnonzero(np.linalg.norm(best_pos-x,axis=1)>1.e-9)
    if not len(sel):return None
    key=obj.shape_key_add(name='Seam • pose relief',from_mix=False)
    try:
        key.value=1.
        coords=ref.copy()
        def sample(p):
            coords[sel]=ref[sel]+p
            key.data.foreach_set('co',np.ascontiguousarray(coords,'f').ravel())
            mesh.update()
            return result()
        inc=.00025/scale.x
        J=np.stack([(sample(v*inc)-x)[sel]/inc for v in np.eye(3)],axis=-1)
        shift=np.linalg.solve(J,(best_pos-x)[sel,:,None])[:,:,0]
        final=ratios(sample(shift))
        if (final<0).sum()>=(start<0).sum():
            obj.shape_key_remove(key)
            return None
        return dict(count=len(sel),max_mm=1000*scale.x*float(np.linalg.norm(shift,axis=1).max()),
                    before=int((start<0).sum()),after=int((final<0).sum()))
    except BaseException:
        obj.shape_key_remove(key)
        raise

