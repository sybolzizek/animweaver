"""Camera-independent guide dynamics for rigged hair in metres (Z up).

Handles dense, regular child curves. Use guide_motion.sampled_offsets instead
when every child needs independent control. No handlers or playback caches.
"""
import numpy as np
from .guide_motion import layered_follow
from .soft_motion import smooth


def norm(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def unit(v):
    return v / np.maximum(norm(v), 1e-10)


def gather(paths, lanes):
    """Register a bundle across its principal transverse axis, using soft bins."""
    x = np.asarray(paths, float)
    if (x.ndim != 3 or x.shape[2] != 3 or x.shape[1] < 4 or not np.isfinite(x).all()
            or not 1 <= lanes <= len(x)):
        raise ValueError('Invalid strands')
    if lanes == 1:
        return x.mean(0, keepdims=True), np.zeros(len(x), int)
    mid = x[:, len(x[0])//2:].mean(1)
    center = mid - mid.mean(0)
    across = center @ np.linalg.eigh(center.T @ center)[1][:, -1]
    t = np.argsort(np.argsort(across, kind='stable'), kind='stable') / max(1,len(x)-1)
    region = np.minimum(lanes - 1, (t * lanes).astype(int))
    mass = np.exp(-.5 * ((t[None] * lanes - .5 - np.arange(lanes)[:,None]) / .92)**2)
    guides = (mass / mass.sum(1,keepdims=True)) @ x.reshape(len(x), -1)
    return guides.reshape(lanes, -1, 3), region


def solve(goals, *, release=.85, softness=.8, start=.23, max_swing=.55,
          support=None, fps=24):
    """Follow measured world trajectories. Constrain tangents, then reconstruct arc length.

    support = (origins, outward unit normals, radii), one moving half-space
    per sample. Acts progressively beyond the pinned sections. Deliberately a
    broad contact proxy, not strand self-collision. Deltas are in world space.
    """
    p = np.asarray(goals, float)
    if (p.ndim!=4 or p.shape[-1]!=3 or p.shape[2]<4 or not 0<=start<.85
            or not 0<max_swing<=1 or not fps>0 or not np.isfinite(p).all()):
        raise ValueError("Invalid guide trajectory")
    chord = np.diff(p,axis=2)
    length = norm(chord)
    arc = np.concatenate([np.zeros_like(length[:,:,:1]),np.cumsum(length,axis=2)],axis=2)
    total = arc[:,:,-1:]
    if np.any(total < 1.e-6):
        raise ValueError("Degenerate guides")
    t = arc / total
    u = smooth(start,1.,t[0,...,0])
    f = layered_follow(p,release * u**.73,softness * u**.68,fps=fps)
    delta = f-p
    # Keep fast turns finite. Let the free end keep flying during landing.
    limit = max_swing * total
    delta /= np.sqrt(1. + (norm(delta)/limit)**2)
    if support is not None:
        base, axis, radius = (np.asarray(a,float) for a in support)
        if (base.shape!=(len(p),3) or axis.shape!=base.shape or radius.shape!=(len(p),)
                or not all(np.isfinite(a).all() for a in (base,axis,radius))
                or np.any(norm(axis) < 1e-6) or np.any(radius<0)):
            raise ValueError("Invalid support track")
        out = unit(axis)[:,None,None,:]
        # The smooth push is computed from the draped goal, before length recovery.
        distance = ((p + delta - base[:,None,None,:]) * out).sum(-1,keepdims=True)
        depth = radius[:,None,None,None]-distance
        delta += out * (.5*(depth + np.hypot(depth, total*.035))) * smooth(start,start+.32,t)
    for _ in range(3):
        delta[:,:,1:-1] = .25*(delta[:,:,:-2]+2*delta[:,:,1:-1]+delta[:,:,2:])
    delta[t[...,0] <= start] = 0
    tangent = chord+np.diff(delta,axis=2)
    # Limit reversal where projected points would fold up into a cusp.
    axis = unit(chord)
    tangent += np.maximum(.28*length-(tangent*axis).sum(-1,keepdims=True),0.)*axis
    moved = unit(tangent) * length
    out = np.zeros_like(p)
    out[:,:,1:] = np.cumsum(moved-chord, axis=2)
    return out


def carrier(scene, frames, samples, *, label="Groom travel"):
    """One shared, keyable Blender guide mesh. Bytes scale with guides, not strands."""
    import bpy
    from .blender_motion import _linear
    s = np.asarray(samples,'f')
    if (s.ndim!=3 or s.shape[2]!=3 or len(s)!=len(frames) or len(s)<2
            or not np.isfinite(s).all() or not np.all(np.diff(frames)>0)):
        raise ValueError("Invalid guide bank")
    me = bpy.data.meshes.new(label)
    me.from_pydata(np.zeros_like(s[0]).tolist(),[],[])
    obj = bpy.data.objects.new(label,me)
    scene.collection.objects.link(obj)
    obj.hide_render=True
    obj.hide_set(True)
    obj.shape_key_add(name='Locked',from_mix=False)
    for k,(time, delta) in enumerate(zip(frames,s)):
        key=obj.shape_key_add(name=f"Travel {time:.3f}",from_mix=False)
        key.data.foreach_set("co",np.ascontiguousarray(delta).ravel())
        for j in range(max(k-1,0),min(k+2,len(frames))):
            key.value=float(k==j)
            key.keyframe_insert('value',frame=float(frames[j]))
    _linear(me.shape_keys.animation_data.action)
    return obj


def transfer(bank, obj, bases, stride, *, graphs=None):
    """Broadcast the local-space offsets of each guide to its children."""
    import bpy
    a = np.asarray(bases,'i')
    if (obj.type!='CURVES' or len(a)!=len(obj.data.curves) or a.min()<0
            or a.max()+stride>len(bank.data.vertices) or stride<2):
        raise ValueError('Wrong guide registration')
    ii = np.empty(len(a)+1,'i')
    obj.data.curve_offset_data.foreach_get('value',ii)
    if np.any(np.diff(ii)!=stride):
        raise ValueError('Each group must have regular child samples')
    if obj.data.attributes.get('aw_guide_first'):
        raise ValueError('Guides already bound')
    attr = obj.data.attributes.new('aw_guide_first','INT','CURVE')
    attr.data.foreach_set('value',np.ascontiguousarray(a))
    obj.data.update_tag()
    if graphs is None: graphs={}
    if (bank,stride) not in graphs:
        g = bpy.data.node_groups.new('Strand inertia • '+str(stride), 'GeometryNodeTree')
        for io in ('INPUT','OUTPUT'):
            g.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
        def node(typ,x,y):
            n=g.nodes.new(typ)
            n.location=(x,y)
            return n
        link=g.links.new
        index=node('GeometryNodeInputIndex',-900,-480)
        rem=node('ShaderNodeMath',-700,-480)
        rem.operation='MODULO'
        rem.inputs[1].default_value=stride
        link(index.outputs[0],rem.inputs[0])
        base=node('GeometryNodeInputNamedAttribute',-700,-220)
        base.data_type='INT'
        base.inputs['Name'].default_value=attr.name
        add=node('ShaderNodeMath',-480,-295)
        add.operation='ADD'
        link(rem.outputs[0],add.inputs[1])
        link(base.outputs['Attribute'],add.inputs[0])
        src=node('GeometryNodeObjectInfo',-520,160)
        src.transform_space='ORIGINAL'
        src.inputs['Object'].default_value=bank
        pos=node('GeometryNodeInputPosition',-495,-160)
        sample=node('GeometryNodeSampleIndex',-240,-120)
        sample.data_type='FLOAT_VECTOR'
        sample.domain='POINT'
        link(src.outputs['Geometry'],sample.inputs['Geometry'])
        link(pos.outputs[0],sample.inputs['Value'])
        link(add.outputs[0],sample.inputs['Index'])
        move=node('GeometryNodeSetPosition',20,70)
        link(node('NodeGroupInput',-230,100).outputs[0],move.inputs[0])
        link(sample.outputs['Value'],move.inputs['Offset'])
        link(move.outputs[0],node('NodeGroupOutput',250,70).inputs[0])
        graphs[bank,stride]=g
    obj.modifiers.new('Guide travel','NODES').node_group=graphs[bank,stride]


def apply(scene, frames, groups, *, fps=24):
    """groups = [(curve object, native world matrix samples, lane count, solve kwargs)]."""
    data, rows, stats = [], [], {}
    offset=0
    for obj,tracks,lanes,opts in groups:
        raw = np.empty((len(obj.data.points),3),'f')
        obj.data.attributes['position'].data.foreach_get('vector',raw.ravel())
        paths=raw.reshape(len(obj.data.curves),-1,3)
        guides, ids = gather(paths,lanes)
        mats=np.asarray(tracks)
        if mats.shape!=(len(frames),4,4): raise ValueError('Expected a transform per exposure')
        linear=mats[:,:3,:3]
        goals=guides[None] @ linear.transpose(0,2,1)[:,None]+mats[:,None,None,:3,3]
        d=solve(goals,fps=fps,**opts)
        stats[obj.name]={'peak':float(norm(d).max()),'strands':len(ids),
                         'root':float(norm(d[:,:,0]).max())}
        data.append(d.reshape(len(d),-1,3) @ np.linalg.inv(linear).transpose(0,2,1))
        rows.append((obj,offset+ids*paths.shape[1],paths.shape[1]))
        offset+=data[-1].shape[1]
    if not data:raise ValueError("No groom selected")
    bank=carrier(scene,frames,np.concatenate(data,axis=1))
    graphs={}
    for row in rows: transfer(bank,*row,graphs=graphs)
    return stats


