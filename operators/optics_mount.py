"""Fit a segmented lens pair and its rim to calibrated face landmarks."""
import bpy
import numpy as np
from mathutils import Matrix


def bridge_path(a, b, diameter, *, upper, style="aviator", count=32):
    """Centreline in frame coordinates. The brow bar spans its two actual welds."""
    from mathutils.geometry import interpolate_bezier
    if style not in ("aviator", "double_arch") or count < 2 or diameter <= 0:
        raise ValueError("Invalid bridge style, sample count or gauge")
    a, b = np.asarray(a, float), np.asarray(b, float)
    if upper and style == "aviator":
        return np.linspace(a, b, count)
    rise = np.array([0, -diameter * .045, diameter * .11])
    return np.array([tuple(v) for v in interpolate_bezier(a, a+rise, b+rise, b, count)])


def bridge_pair(base):
    """Find the two weld-to-weld wires on an existing mount, even after renaming."""
    wires = []
    for obj in base.children:
        if obj.type != 'CURVE' or len(obj.data.splines) != 1:
            continue
        sp = obj.data.splines[0]
        if sp.type != 'POLY' or len(sp.points) < 2:
            continue
        p = np.array([(obj.matrix_local @ q.co.to_3d())[:] for q in sp.points])
        wires.append((obj, sp.use_cyclic_u, p))
    rings = [p for ob, loop, p in wires if loop]
    if len(rings) != 2:
        raise ValueError("Expected two closed eyewires")
    tol = min(np.ptp(p[:, 0]) for p in rings) * .001
    def joined(p, ring):
        return np.linalg.norm(ring - p, axis=1).min() <= tol
    pair = []
    for obj, loop, p in wires:
        if loop:
            continue
        if any(joined(p[0], rings[k]) and joined(p[-1], rings[1-k]) for k in range(2)):
            pair.append((p[[0, -1], 2].mean(), obj))
    if len(pair) != 2 or abs(pair[0][0] - pair[1][0]) <= tol:
        raise ValueError("Expected two distinct bridges seated on opposite rims")
    return tuple(obj for _, obj in sorted(pair, key=lambda q: q[0]))


def straighten_brow(base):
    """Upgrade a fitted double arch in place without touching the nasal bridge."""
    _, brow = bridge_pair(base)
    if brow.data.users > 1:
        brow.data = brow.data.copy()
    points = brow.data.splines[0].points
    line = bridge_path(points[0].co[:3], points[-1].co[:3], 1., upper=True, count=len(points))
    for point, xyz in zip(points, line):
        point.co = (*xyz, point.co.w)
    brow.data.update_tag()
    bpy.context.view_layer.update()
    return brow


def mount(file,archive,rig,glass,alloy,*,surface=None,bridge_style="aviator"):
    """Fit in rig rest space. Pass a welded rest surface for evaluated contact."""
    from mathutils.bvhtree import BVHTree
    data=np.load(file)
    contour=data['contour']
    head=np.load(archive/'mesh.npz')['vertices'][:,[0,2,1]]*[.01,-.01,.01]
    ears=head[np.load(archive/'atlas.npz')['ears']]
    eye=np.array([rig.data.bones['Eye.'+k].head_local[:] for k in 'LR'])
    center=eye.mean(0)
    span=np.linalg.norm(eye[0]-eye[1])
    unit=span/64
    scale=span*.46/contour[:,0].mean()
    rim=contour*scale
    rim[:,0]+=span*.535-rim[:,0].mean()
    if surface is None:
        tree3=BVHTree.FromPolygons(head,np.load(archive/'mesh.npz')['faces'],all_triangles=True)
    else:
        if rig.data.pose_position!='REST': raise ValueError('Fit optics in rest pose')
        dg=bpy.context.evaluated_depsgraph_get()
        me=surface.evaluated_get(dg).data
        transform=rig.matrix_world.inverted()@surface.matrix_world
        tree3=BVHTree.FromPolygons([transform@v.co for v in me.vertices],
                                  [tuple(f.vertices) for f in me.polygons])
    base=bpy.data.objects.new('Fitted optics',None)
    bpy.context.scene.collection.objects.link(base)
    base.parent=rig;base.parent_type='BONE';base.parent_bone='Neck'
    joint=rig.data.bones['Neck']
    base.matrix_parent_inverse=(joint.matrix_local@Matrix.Translation((0,joint.length,0))).inverted()
    def attach(o,mat):
        bpy.context.scene.collection.objects.link(o)
        o.parent=base;o.data.materials.append(mat)
    diameter=np.ptp(rim[:,0])
    def wire(p,r,loop=False):
        cu=bpy.data.curves.new('Frame','CURVE')
        cu.dimensions='3D';cu.bevel_depth=r*diameter;cu.bevel_resolution=3
        sp=cu.splines.new('POLY');sp.points.add(len(p)-1);sp.use_cyclic_u=loop
        sp.points.foreach_set('co',np.asarray(np.c_[p,np.ones(len(p))],'f').ravel())
        attach(bpy.data.objects.new('Frame',cu),alloy)
    near=center[1]-span
    def lift(xy):
        x,y=xy.T
        return np.stack([center[0]+x,near+.30*x*x/span+.055*y*y/diameter+.04*y,center[2]+3*unit-y],1)
    def hit(q):
        return tree3.ray_cast(q,(0,1,0),2*span)[0]
    # Sweep the entire lens back to the face, excluding the empty central slot.
    sample=np.vstack([rim.mean(0)+k*(rim-rim.mean(0)) for k in np.linspace(0,1,12)])
    candidates=lift(np.vstack([sample,sample*[-1,1]]))
    travel=min(h[1]-q[1] for q in candidates if (h:=hit(q)) is not None)
    near+=travel-2.8*unit
    for _ in range(16):
        gap=min(tree3.find_nearest(q)[3] for q in lift(np.vstack([rim,rim*[-1,1]])))
        if gap>=2*unit:break
        near-=.4*unit
    else:raise ValueError('Insufficient rim clearance')
    glass=glass.copy()
    tree=glass.node_tree
    bs=tree.nodes.get('Principled BSDF')
    attr=tree.nodes.new('ShaderNodeAttribute');attr.attribute_name='Measured tint'
    tree.links.new(attr.outputs['Color'],bs.inputs['Base Color'])
    for sign in [-1,1]:
        xy=rim*[sign,1]
        ring=lift(xy)
        wire(ring,.016,True)
        # Conform the bearing surface to the nasal wall, then connect its
        # outer face to the nearest point of the eyewire.
        seed=hit(center+unit*np.array([sign*6.5,-64,-6]))
        if seed is None:raise ValueError('No nasal support')
        q=np.array(seed)
        normal=np.array(tree3.find_nearest(q)[1])
        if normal[1]>0:normal*=-1
        across=np.cross(normal,[0.,0.,1.]);across/=np.linalg.norm(across)
        along=np.cross(across,normal)
        pad=[q]
        for k in range(1,5):
            for t in np.arange(32)*np.pi/16:
                x=q+unit*k/4*(along*5*np.cos(t)+across*2*np.sin(t))
                pad.append(np.array(tree3.find_nearest(x)[0]))
        faces=[(0,1+j,1+(j+1)%32) for j in range(32)]
        faces.extend((i+j,i+32+j,i+32+(j+1)%32,i+(j+1)%32)
                     for i in (1,33,65) for j in range(32))
        padmesh=bpy.data.meshes.new('Nasal bearing')
        padmesh.from_pydata(np.array(pad)+normal*.07*unit,[],faces)
        padob=bpy.data.objects.new('Nose pad',padmesh);attach(padob,alloy)
        solid=padob.modifiers.new('Backing','SOLIDIFY')
        solid.offset=1;solid.thickness=1.1*unit
        wire([ring[np.linalg.norm(ring-q,axis=1).argmin()],q+normal*.95*unit],.012)
        n=len(ring)
        uv=np.vstack([xy.mean(0)+k*(xy-xy.mean(0)) for k in np.linspace(.001,1,18)])
        faces=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(17) for i in range(n)]
        if sign<0:faces=[f[::-1] for f in faces]
        me=bpy.data.meshes.new('Optical shell')
        me.from_pydata(lift(uv),[],faces)
        me.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
        # Estimate the vertical tint from interior samples, rejecting reflections.
        y=contour[:,1];rows=np.linspace(y.min(),y.max(),10)
        tones=np.array([np.median(data['colors'][np.argsort(abs(y-k))[:24]],0) for k in rows])/255
        values=np.stack([np.interp(uv[:,1],rows*scale,tone) for tone in tones.T],1)**2.2
        field=me.color_attributes.new(name='Measured tint',type='FLOAT_COLOR',domain='POINT')
        field.data.foreach_set('color',np.asarray(np.c_[values,np.ones(len(values))],'f').ravel())
        ob=bpy.data.objects.new('Tinted lens',me);attach(ob,glass)
        ob.modifiers.new('Glass thickness','SOLIDIFY').thickness=.012*diameter
        temple=ring[xy[:,0].argmax() if sign>0 else xy[:,0].argmin()]
        ear=ears[sign*ears[:,0]>0]
        end=ear[ear[:,2]>=np.quantile(ear[:,2],.8)].mean(0)
        # Find the shortest route to the root of the ear outside the scan.
        from mathutils.geometry import convex_hull_2d
        from mathutils import Vector
        side=head[(abs(head[:,2]-temple[2])<diameter*.10)&(head[:,0]*sign>0)]
        side=side[(side[:,1]>temple[1])&(side[:,1]<end[1])]
        plane=np.vstack([temple[:2],side[:,:2]+[sign*diameter*.026,0],end[:2]])
        ids=convex_hull_2d([Vector(q) for q in plane])
        if 0 not in ids or len(plane)-1 not in ids:
            raise ValueError('Optical hinge or ear sits inside head')
        ids=np.roll(ids,-ids.index(0))
        ix=list(ids).index(len(plane)-1)
        route=max([ids[:ix+1],np.r_[0,ids[ix:][::-1]]],key=lambda a:sign*plane[a,0].mean())
        p=plane[route]
        ys=np.linspace(temple[1],end[1],96)
        path=np.c_[np.interp(ys,p[:,1],p[:,0]),ys,np.linspace(temple[2],end[2],len(ys))]
        # The convex hull is just an initial route. Seat the tip and keep the
        # swept tube outside the evaluated ear, including between hull vertices.
        for i,point in enumerate(path):
            outer=tree3.ray_cast(point+[sign*span,0,0],(-sign,0,0),span*1.5)[0]
            if outer is not None and i:
                limit=outer[0]*sign+.02*diameter
                path[i,0]=sign*max(limit,point[0]*sign)
        for _ in range(20):
            path[1:-1]=.5*path[1:-1]+.25*(path[:-2]+path[2:])
            for i in range(1,len(path)):
                h,n,_,d=tree3.find_nearest(path[i])
                offset=(path[i]-h)@np.array(n)
                clearance=.018*diameter+.08*unit
                if offset<clearance or i==len(path)-1:
                    path[i]=np.array(h)+np.array(n)*clearance
        wire(path,.018)
    for fraction in (0.,.87):
        level=rim[:,1].min()*fraction
        which=np.argmin(rim[:,0]+3*abs(rim[:,1]-level))
        a=lift(rim[[which]])[0]
        b=a.copy();b[0]=2*center[0]-a[0]
        wire(bridge_path(a,b,diameter,upper=fraction>0,style=bridge_style),.014)
    return base


def mirror_view(lens, subject, *, uv=(.5,.5), axis=(0,-1,0)):
    """Find a camera ray for the reflection of a world-space point.

    uv selects the horizontal and vertical position in a local XZ aperture.
    Intersect the outer shell, then interpolate its shading normal rather
    than aiming at the lens object's origin or a faceted triangle normal.
    Return the surface point and the incident viewing direction.
    """
    from mathutils import Vector
    from mathutils.geometry import barycentric_transform
    from mathutils.bvhtree import BVHTree
    obj=lens.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me=obj.data
    me.calc_loop_triangles()
    xyz=[v.co.copy() for v in me.vertices]
    triangles=[tuple(t.vertices) for t in me.loop_triangles]
    tree=BVHTree.FromPolygons(xyz,triangles,all_triangles=True)
    n=Vector(axis).normalized()
    if not n.length or not all(0<=k<=1 for k in uv):
        raise ValueError('Invalid aperture or axis')
    a,b=np.min(xyz,0),np.max(xyz,0)
    d=np.linalg.norm(b-a)
    point=Vector(a+(b-a)*np.array((uv[0],.5,uv[1])))
    p,fn,i,_=tree.ray_cast(point+n*d,-n,2*d)
    if p is None:
        raise ValueError('Outside the lens')
    a,b,c=triangles[i]
    N=barycentric_transform(p,xyz[a],xyz[b],xyz[c],
                            *(me.vertices[k].normal for k in (a,b,c)))
    W=obj.matrix_world
    normal=(W.to_3x3().inverted().transposed()@N).normalized()
    position=W@p
    ray=(Vector(subject)-position).normalized()
    if ray.dot(normal)<=0:
        raise ValueError('Target is behind the reflector')
    return position,ray.reflect(normal).normalized()


def coating(mat, *, reflectance=.26, roughness=.045, tint=(.88,.92,1.), transmission=.035):
    """Keep the measured dye and put a smooth reflecting interface over it."""
    if not all(0<=v<=1 for v in (reflectance,roughness,transmission)):
        raise ValueError('Invalid coating')
    t=mat.node_tree
    p=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED')
    p.inputs['Specular IOR Level'].default_value=.19
    p.inputs['Metallic'].default_value=.14
    p.inputs['Transmission Weight'].default_value=transmission
    p.inputs['Roughness'].default_value=.21
    p.inputs['Coat Weight'].default_value=.0
    out=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
    base=out.inputs['Surface'].links[0].from_socket
    top=t.nodes.new('ShaderNodeBsdfAnisotropic')
    top.inputs['Color'].default_value=(*tint,1)
    top.inputs['Roughness'].default_value=roughness
    mix=t.nodes.new('ShaderNodeMixShader')
    mix.inputs[0].default_value=reflectance
    t.links.new(base,mix.inputs[1])
    t.links.new(top.outputs[0],mix.inputs[2])
    t.links.new(mix.outputs[0],out.inputs['Surface'])
    top.location=p.location.x+270,p.location.y+190
    mix.location=p.location.x+540,p.location.y+90
    out.location=mix.location.x+245,mix.location.y

