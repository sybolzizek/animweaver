"""Read-only inputs. Store a neutral, independently switchable inspection scene."""
import bpy as b
import numpy as np
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from operators.asset_guard import snapshot,require_unchanged
from operators.portrait_run.portrait_groom import installed_surface
from operators.portrait_run.curves import shader
from operators.portrait_relief import add_strands
from operators.surface_fibers import grow
from operators.neck_surface import narrow_section,weld


def local(v):
    return v[:,[0,2,1]]*np.array([.01,-.01,.01])


def beard(head,evidence,span):
    mesh=head.data
    gain=mesh.attributes.new('Follicle tint','FLOAT','POINT')
    gain.data.foreach_set('value',np.ascontiguousarray(evidence['gain'],'f'))
    raw=np.c_[evidence['density'],local(evidence['comb'])*100]
    for i,column in enumerate(raw.T):
        a=mesh.attributes.new('Observation '+str(i),'FLOAT','POINT')
        a.data.foreach_set('value',np.ascontiguousarray(column,'f'))
    b.context.view_layer.update()
    surf=installed_surface(head)
    ev=head.evaluated_get(b.context.evaluated_depsgraph_get()).data
    field=np.empty((4,len(surf.p)),'f')
    for i,row in enumerate(field):
        ev.attributes['Observation '+str(i)].data.foreach_get('value',row)
    def grade(points,normals,features):
        strength=np.clip((features[:,0]-.12)/.88,0,1)
        direction=features[:,1:].copy()
        direction[:,2]-=.35
        return strength**1.55,span*(.005+.028*strength),direction
    if field[0].max()<.2:raise ValueError('No supported facial hair')
    area=surf.p[surf.f]
    size=np.linalg.norm(np.cross(area[:,1]-area[:,0],area[:,2]-area[:,0]),axis=1)/2
    support=np.sum(size*grade(None,None,field.T[surf.f].mean(1))[0])
    count=max(1,round(29000*support/span**2))
    paths,radii=grow(surf,grade,count,field=field.T,seed=41,radius=span*.00031)
    return add_strands('Observed facial fibers',paths,radii,shader('Beard',.82,.54,random_color=.2),b.context.scene.collection)


def pigment(obj):
    material=obj.data.materials[0].copy()
    obj.data.materials[0]=material
    tree=material.node_tree
    base=tree.nodes.get('Principled BSDF').inputs['Base Color']
    # Pigment belongs to the facial layer only. Preserve the socket boundary.
    transition=tree.nodes.get('Socket transition')
    if transition:base=transition.inputs[1]
    source=base.links[0].from_socket
    field=tree.nodes.new('ShaderNodeAttribute')
    field.attribute_name='Follicle tint'
    mul=tree.nodes.new('ShaderNodeMixRGB')
    mul.blend_type='MULTIPLY'
    mul.label='Observed stubble | set factor to zero to disable'
    mul.inputs[0].default_value=1
    tree.links.new(source,mul.inputs[1])
    tree.links.new(field.outputs['Fac'],mul.inputs[2])
    tree.links.new(mul.outputs[0],base)


def study(d,source,torso,part,check_only):
    s=b.context.scene
    data=np.load(d/'observations.npz')
    head=s.objects['Portrait']
    state=snapshot(head)
    p=local(data['source'])
    src=np.empty((len(head.data.vertices),3),'f')
    head.data.vertices.foreach_get('co',src.ravel())
    if not np.allclose(p,src,atol=1.e-5):raise ValueError('Head does not match calibration archive')
    for ob in s.objects:
        if ob.type=='LIGHT' and ob.name in ('Crown light','Edge light'):ob.hide_render=True
    candidate=head.copy();candidate.data=head.data.copy()
    candidate.name='Depth candidate'
    s.collection.objects.link(candidate)
    key=candidate.shape_key_add(name='Profile residual',from_mix=False)
    key.data.foreach_set('co',np.ascontiguousarray(local(data['fit']),'f').ravel())
    key.value=1.
    joints=local(np.load(source/'controls.npz')['joints'])
    span,z=narrow_section(p,data['faces'],joints[:2,2])
    fibers=beard(candidate,data,span)
    body=joined=None
    if torso!='-':
        with b.data.libraries.load(torso) as (src,dst):
            if part not in src.objects:raise ValueError('Missing torso mesh')
            dst.objects=[part]
        body=dst.objects[0];body.parent=None;body.animation_data_clear();body.matrix_basis.identity()
        s.collection.objects.link(body)
        b.context.view_layer.update()
        joined=weld(candidate,body,span,z)
        body.hide_render=True;body.hide_set(True)
    if not joined:
        joined=candidate.copy()
        joined.data=candidate.data.copy()
        s.collection.objects.link(joined)
    pigment(joined)
    require_unchanged(state,head)
    print('NECK',span,z,'FIBERS',len(fibers.data.curves),flush=True)
    if check_only:return
    def show(which):
        for ob in (head,candidate,joined,fibers):
            if ob:
                active=ob in which
                ob.hide_render=not active;ob.hide_set(not active)
    def render(label,views):
        for name in views:
            s.camera=s.objects[name]
            s.render.filepath=str(d/(label+'_'+name+'.png'))
            b.ops.render.render(write_still=True)
    pref=b.context.preferences.addons['cycles'].preferences
    try:
        pref.compute_device_type='OPTIX';pref.refresh_devices()
        for dev in pref.devices:dev.use=dev.type=='OPTIX'
        s.cycles.device='GPU' if any(dev.use for dev in pref.devices) else 'CPU'
    except (TypeError,ValueError):s.cycles.device='CPU'
    s.render.engine='CYCLES';s.cycles.samples=32;s.cycles.use_denoising=True
    s.render.resolution_x=849;s.render.resolution_y=1080;s.render.resolution_percentage=100
    s.render.use_persistent_data=True;s.render.image_settings.file_format='PNG'
    views=('Front','Oblique','Profile')
    show([joined or candidate,fibers]);s.camera=s.objects['Oblique']
    s.render.filepath='//Review/'
    b.ops.wm.save_as_mainfile(filepath=str(d/'Study.blend'),compress=True)
    show([head]);render('Original',views)
    show([candidate]);render('Depth',views)
    show([joined or candidate,fibers]);render('Dressed',views+('Unseen',))


if __name__=='__main__':
    d,source,torso,part,*options=sys.argv[sys.argv.index('--')+1:]
    study(Path(d),Path(source),torso,part,'--check' in options)

