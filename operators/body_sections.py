"""Retarget a registered MakeHuman support surface to a Rigify skeleton."""
import numpy as np
from .section_map import section_values
from .mh_core import read_core


def trunk_map(points, source, target, *, depth=None):
    """Rows: hip midpoint, shoulder midpoint, head pivot and skull apex; fourth column is full breadth."""
    p, a, b = [np.asarray(x, float) for x in (points,source,target)]
    if a.shape != (4,4) or b.shape != a.shape or p.ndim!=2 or p.shape[1]!=3:
        raise ValueError("Expected Nx3 points and four xyz/breadth stations")
    if any(not np.isfinite(x).all() for x in (p,a,b)) or any(
        (np.diff(x[:,2])<=0).any() or (x[:,3]<=0).any() for x in (a,b)):
        raise ValueError("Invalid section ordering or breadth")
    width = b[:,3]/a[:,3]
    height = np.diff(b[:,2])/np.diff(a[:,2])
    if depth is None:
        # Without side measurements use geometric mean scale, not unit depth.
        depth = np.sqrt(width*height[[0,0,2,2]])
    depth = np.asarray(depth,float)
    if depth.shape!=(4,) or not np.isfinite(depth).all() or (depth<=0).any():
        raise ValueError("Expected positive relative depths")
    fields = np.column_stack([a[:,2],b[:,2],width,depth,b[:,0]-width*a[:,0],b[:,1]-depth*a[:,1]])
    z,w,d,x,y = section_values(p[:,2],fields).T
    z += height[0]*np.minimum(0,p[:,2]-a[0,2])+height[-1]*np.maximum(0,p[:,2]-a[-1,2])
    return np.column_stack((p[:,0]*w+x,p[:,1]*d+y,z))


def adapt_support(mesh,rig,folder,targets,*,depth=None):
    """Add a reversible rest-space key. Preserve weights, modifiers, rig, ground anchors and action."""
    from .rigify_targets import aim
    p,faces,bones,weights=read_core(folder,targets)
    data=mesh.data
    if data.shape_keys or len(data.vertices)!=len(p) or len(data.polygons)!=len(faces) or any(
            tuple(face.vertices)!=tuple(ids) for face,ids in zip(data.polygons,faces)):
        raise ValueError("Requires the original, unmodified MakeHuman body topology without keys")
    if not np.allclose(mesh.matrix_world,rig.matrix_world):
        raise ValueError("Body and rig must share mesh space")
    old=np.array([v.co[:] for v in data.vertices])
    def src(key):return bones[key][1]
    def dst(key):return np.array(rig.data.bones['DEF-'+key].head_local)
    def station(fn,key):
        l,r=[fn(key+'.'+s) for s in 'LR']
        return [*((l+r)/2),abs(l[0]-r[0])]
    def sections(fn,hip,arm,head,top):
        h=fn(head)
        return np.array([station(fn,hip),station(fn,arm),[*h,top[2]-h[2]],[*top,top[2]-h[2]]])
    a=sections(src,'upperleg01','upperarm01','head',bones['head'][2])
    b=sections(dst,'thigh','upper_arm','spine.006',np.array(rig.data.bones['DEF-spine.006'].tail_local))
    trunk=trunk_map(p,a,b,depth=depth)
    wsum=sum(weights.values())
    if np.any(wsum<=0):raise ValueError("Missing body weights")
    q=trunk.copy()
    for side in ('.L','.R'):
        for label,end,new,newend in [('upperarm','lowerarm01','upper_arm','forearm'),
            ('lowerarm','wrist','forearm','hand'),('upperleg','lowerleg01','thigh','shin'),
            ('lowerleg','foot','shin','foot')]:
            origin=src(label+'01'+side)
            goal=dst(new+side)
            u=src(end+side)-origin
            v=dst(newend+side)-goal
            scale=np.linalg.norm(v)/np.linalg.norm(u)
            t=(p-origin)@u/(u@u)
            radial=p-origin-t[:,None]*u
            posed=goal+t[:,None]*v+scale*(radial@aim(u,v).T)
            mask=sum(w for key,w in weights.items() if key.endswith(side) and key.startswith(label))/wsum
            if label in ('lowerleg','lowerarm'):
                # Blend to the already registered hands and feet before the distal joint.
                f=np.clip(t,0,1)
                posed += (old-posed)*(f*f*(3-2*f))[:,None]
            q+=(posed-trunk)*mask[:,None]
    fixed=sum(w for key,w in weights.items() if key.startswith(('finger','wrist','metacarpal','foot','toe')))/wsum
    q+=(old-trunk)*fixed[:,None]
    # Diffuse the change only. Smoothing the actual surface loses muscle contours.
    edges=np.array([e.vertices[:] for e in data.edges])
    i,j=np.concatenate((edges,edges[:,::-1])).T
    step=q-old
    for _ in range(5):
        avg=np.stack([np.bincount(i,step[j,k],minlength=len(p)) for k in range(3)],axis=1)
        avg/=np.maximum(1,np.bincount(i,minlength=len(p)))[:,None]
        step=.55*step+.45*avg
    step[fixed>.999]=0
    if not np.isfinite(step).all():raise ValueError("Nonfinite fit")
    mesh.shape_key_add(name='Basis')
    key=mesh.shape_key_add(name='Section fit',from_mix=False)
    key.data.foreach_set('co',np.ascontiguousarray(old+step,'f').ravel())
    key.value=1.
    data.update()
    return key


def transfer_frames(source, fitted, edges):
    """Local rotation from a registered rest surface to the actor's bind pose."""
    p,q = np.asarray(source,float),np.asarray(fitted,float)
    if p.shape!=q.shape or p.ndim!=2 or p.shape[1]!=3 or not np.isfinite([p,q]).all():
        raise ValueError("Expected registered finite Nx3 meshes")
    edges=np.asarray(edges,int)
    if edges.ndim!=2 or edges.shape[1]!=2 or np.any(edges<0) or np.any(edges>=len(p)):
        raise ValueError("Invalid surface adjacency")
    i,j=np.concatenate((edges,edges[:,::-1])).T
    A,B=p[j]-p[i],q[j]-q[i]
    C=np.zeros((len(p),3,3))
    np.add.at(C,i,B[:,:,None]*A[:,None,:])
    U,s,V=np.linalg.svd(C)
    if np.any(s[:,1]<1e-14):raise ValueError("Degenerate local frame")
    U[:,:,2]*=np.linalg.det(U@V)[:,None]
    return U@V


def body_channels(mesh, folder, targets, channels, *, anchor='Section fit'):
    """Transfer authored MakeHuman deltas in skin frames, without moving joint pivots.

    channels maps key name to (file list, initial value). Relative keys remain
    independently adjustable. All files share the core OBJ vertex numbering.
    """
    from pathlib import Path
    source,faces,_,_=read_core(folder,targets)
    data=mesh.data
    if len(data.vertices)!=len(source) or len(data.polygons)!=len(faces) or any(
        tuple(f.vertices)!=tuple(ids) for f,ids in zip(data.polygons,faces)):
        raise ValueError("Topology mismatch")
    keys=data.shape_keys.key_blocks
    base=keys[anchor]
    fitted=np.array([v.co[:] for v in base.data])
    frames=transfer_frames(source,fitted,[e.vertices[:] for e in data.edges])
    # Use original OBJ numbering, including helper vertices outside body.
    ids=set()
    group=None
    for line in (Path(folder)/'base.obj').read_text(encoding='utf8').splitlines():
        if line.startswith('g '):group=line.split()[1]
        if group=='body' and line.startswith('f '):
            ids.update(int(v.split('/')[0])-1 for v in line.split()[1:])
    lookup={v:i for i,v in enumerate(sorted(ids))}
    values={}
    for name,(files,value) in channels.items():
        if name in keys or not files or not 0<=value<=1:raise ValueError(name)
        delta=np.zeros_like(source)
        for file in files:
            rows=np.loadtxt(Path(folder)/file,ndmin=2)
            if rows.shape[1]!=4 or not np.isfinite(rows).all():raise ValueError(file)
            for idx,x,y,z in rows:
                if idx in lookup:delta[lookup[idx]]+=[x,-z,y]
        if not delta.any():raise ValueError('No body displacement: '+name)
        values[name]=(fitted+np.einsum('nij,nj->ni',frames,delta*.1),value)
    for name,(points,value) in values.items():
        k=mesh.shape_key_add(name=name,from_mix=False)
        k.relative_key=base
        k.data.foreach_set('co',np.ascontiguousarray(points,'f').ravel())
        k.value=value
    data.update()
    return list(values)


def morphology(mesh,folder,targets,variants,*,anchor="Section fit",regions=("DEF-spine","DEF-shoulder","DEF-upper_arm","DEF-forearm","DEF-thigh","DEF-shin")):
    """Add whole-body target differences, sharing a budget with the current morphology.
    Each variant maps a user label to (full MakeHuman target mix, blend coefficient).
    Keep the existing rest skeleton and exclude head, distal hands and feet.
    """
    from .section_map import region_weights
    source,faces,_,_=read_core(folder,targets)
    keys=mesh.data.shape_keys.key_blocks
    if len(source)!=len(mesh.data.vertices) or len(faces)!=len(mesh.data.polygons) or any(tuple(f.vertices)!=tuple(row) for f,row in zip(mesh.data.polygons,faces)):
        raise ValueError("Morphology requires matching core connectivity")
    if not variants or any(name in keys for name in variants):
        raise ValueError("Provide new morphology labels")
    coeff=np.asarray([v for _,v in variants.values()],float)
    if not np.isfinite(coeff).all() or min(coeff)<0 or sum(coeff)>1+1e-8:
        raise ValueError("Morphology weights must be nonnegative and sum to at most one")
    fitted=np.array([v.co[:] for v in keys[anchor].data])
    frames=transfer_frames(source,fitted,[e.vertices[:] for e in mesh.data.edges])
    support=region_weights(mesh,mesh,regions)*(1-region_weights(mesh,mesh,("DEF-spine.006",)))
    shapes={}
    for name,(config,_) in variants.items():
        delta=read_core(folder,config)[0]-source
        field=np.einsum('vij,vj->vi',frames,delta)*support[:,None]
        if not np.isfinite(field).all():raise ValueError("Nonfinite shape")
        shapes[name]=fitted+field
    for name,points in shapes.items():
        key=mesh.shape_key_add(name=name,from_mix=False)
        key.relative_key=keys[anchor]
        key.data.foreach_set('co',np.ascontiguousarray(points,'f').ravel())
        key.value=variants[name][1]
    mesh.data.update()
    return list(shapes)

