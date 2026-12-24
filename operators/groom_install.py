"""Editable Blender Curves, rig-local tip inertia and a reproducible review orbit."""
import json
from math import sin,cos,pi
import bpy as b
from mathutils import Vector,Quaternion
import numpy as np
from operators.portrait_relief import add_strands
from operators.portrait_run.curves import shader
from operators.portrait_run.portrait_groom import installed_surface
from operators.render_layer_bind import mount_rest


def follow(obj,paths,center,unit):
    # Smoothly blend delayed rotation below eye level. Each root remains stationary.
    depth=np.clip((.31-(paths[:,:,2]-center[2])/unit)/1.85,0,1)
    weight=depth**2*(3-2*depth)*np.minimum(1,np.linspace(0,5,paths.shape[1]))
    attr=obj.data.attributes.new('Free length','FLOAT','POINT')
    attr.data.foreach_set('value',np.ascontiguousarray(weight,'f').ravel())
    tree=b.data.node_groups.new('Free length inertia','GeometryNodeTree')
    for direction in ('INPUT','OUTPUT'):
        tree.interface.new_socket(name='Geometry',in_out=direction,socket_type='NodeSocketGeometry')
    def node(kind,x,y):
        n=tree.nodes.new(kind)
        n.location=(x,y)
        return n
    src=node('NodeGroupInput',-600,260)
    dst=node('NodeGroupOutput',520,260)
    field=node('GeometryNodeInputNamedAttribute',-640,-160)
    field.data_type='FLOAT'
    field.inputs['Name'].default_value=attr.name
    mul=node('ShaderNodeMath',-380,-160)
    mul.operation='MULTIPLY'
    pos=node('GeometryNodeInputPosition',-360,30)
    rot=node('ShaderNodeVectorRotate',-100,40)
    rot.rotation_type='Z_AXIS'
    rot.inputs['Center'].default_value=center
    setpos=node('GeometryNodeSetPosition',220,260)
    link=tree.links.new
    link(src.outputs[0],setpos.inputs['Geometry'])
    link(pos.outputs[0],rot.inputs['Vector'])
    link(field.outputs['Attribute'],mul.inputs[0])
    link(mul.outputs[0],rot.inputs['Angle'])
    link(rot.outputs[0],setpos.inputs['Position'])
    link(setpos.outputs[0],dst.inputs[0])
    obj.modifiers.new('Tip response','NODES').node_group=tree
    return mul.inputs[1]


def pose_camera(cam,target,unit,angle,elevation=.06):
    cam.location=target+Vector((sin(angle),-cos(angle),elevation))*unit*9
    cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()


def orbit(scene,cam,target,unit,rig,lag):
    neck=rig.pose.bones['Neck']
    neck.rotation_mode='QUATERNION'
    basis=neck.bone.matrix_local.to_3x3().inverted()
    scene.frame_start,scene.frame_end=1,84
    scene.render.fps=24
    scene.render.fps_base=1
    delayed=speed=0.
    for frame in range(1,85):
        t=(frame-1)/84
        yaw=-.36*sin(2*pi*t)**3
        neck.rotation_quaternion=Quaternion(basis@Vector((0,0,1)),yaw)
        neck.keyframe_insert('rotation_quaternion',frame=frame)
        for _ in range(6):
            speed+=((yaw-delayed)*145-speed*17)/144
            delayed+=speed/144
        lag.default_value=delayed-yaw
        lag.keyframe_insert('default_value',frame=frame)
        pose_camera(cam,target,unit,2*pi*t,.06+.29*sin(pi*t)**2)
        for key in ('location','rotation_euler'):
            cam.keyframe_insert(key,frame=frame)
    scene.frame_set(1)


def install(scene,d):
    from operators.asset_guard import snapshot,require_unchanged
    head=scene.objects['Portrait']
    initial=snapshot(head)
    fit=json.loads((d/'fit.json').read_text(encoding='utf8'))
    scalp=np.load(d/'scalp.npz')
    center,unit=scalp['center'],float(scalp['unit'])
    rig=scene.objects['Portrait rig']
    surf=installed_surface(scene.objects['Portrait'])
    for name in ('Part','Crown','Sweep','Nape','Temple'):
        for suffix in ('',' guides'):
            old=scene.objects.get(name+suffix)
            if old and old.type=='CURVES':
                old.hide_render=old.hide_viewport=True
    group=b.data.collections.new('Reference groom')
    scene.collection.children.link(group)
    mat=shader('Reference fibers',float(np.clip(1.-fit['tone']/174,.1,.93)),
               .36-.10*fit['wet'],red=.085,radial=.46,random_color=.145)
    raw=np.load(d/'fibers.npy',mmap_mode='r')
    paths=surf.rebind(raw[:,:,:3],fade=.105,clearance=-.002*unit)[0].astype('f')
    hair=add_strands('Fitted hair',paths,raw[:,:,3],mat,group)
    growth=np.load(d/'growth.npz')
    short=surf.rebind(growth['paths'],fade=.24,clearance=-.001*unit)[0]
    coat=add_strands('Part growth',short,growth['radii'],mat,group)
    guides=add_strands('Source guides',np.load(d/'guides.npz')['paths'],.002*unit,mat,group)
    guides.hide_render=guides.hide_viewport=True
    b.context.view_layer.update()
    for obj in (hair,guides,coat):mount_rest(obj,rig,'Neck')
    for library in head.users_collection:
        if library.get('aw_portrait'):
            for part in (hair,coat):
                library.objects.link(part)
    target=Vector(center)-Vector((0,0,.215*unit))
    camera=b.data.cameras.new('Hair study')
    camera.type='ORTHO'
    camera.ortho_scale=3.68*unit
    cam=b.data.objects.new('Review',camera)
    group.objects.link(cam)
    scene.camera=cam
    for name,xyz,color,power in [('Crown light',(-1,1,4.6),(.89,.93,1),105),
                                ('Edge light',(2,4,1),(.57,.75,1),150)]:
        light=b.data.lights.new(name,'AREA')
        light.energy=power*unit**2
        light.size=2.7*unit
        light.color=color
        lamp=b.data.objects.new(name,light)
        group.objects.link(lamp)
        lamp.location=target+Vector(xyz)*unit
        lamp.rotation_euler=(target-lamp.location).to_track_quat('-Z','Y').to_euler()
    pref=b.context.preferences.addons['cycles'].preferences
    try:
        pref.compute_device_type='OPTIX'
        pref.refresh_devices()
        for dev in pref.devices:dev.use=dev.type=='OPTIX'
        scene.cycles.device='GPU' if any(dev.use for dev in pref.devices) else 'CPU'
    except (ValueError,TypeError):
        scene.cycles.device='CPU'
    scene.render.engine='CYCLES'
    scene.cycles.use_denoising=True
    scene.render.use_persistent_data=True
    scene.render.resolution_percentage=100
    scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.film_transparent=False
    scene.render.resolution_x=scene.render.resolution_y=900
    scene.cycles.samples=36
    pose_camera(cam,target,unit,0)
    if fit['motion']:
        orbit(scene,cam,target,unit,rig,follow(hair,paths,center,unit))
    scene.render.filepath='//frames/'
    require_unchanged(initial,head)
    b.ops.wm.save_as_mainfile(filepath=str(d/'Groom.blend'),compress=True)
    if fit.get('asset_only'):return
    cam.animation_data_clear()
    for name,angle,elev in [('Front',0,.035),('Profile',pi/2,.04),('Back',pi,.08),
                            ('Oblique',.76,.12),('Part',-.22,2.1)]:
        pose_camera(cam,target,unit,angle,elev)
        scene.render.filepath=str(d/(name+'.png'))
        b.ops.render.render(write_still=True)
    if fit['motion']:
        # Restore the saved animated camera for the sequence.
        b.ops.wm.open_mainfile(filepath=str(d/'Groom.blend'),load_ui=False)
        scene=b.context.scene
        scene.render.resolution_x=scene.render.resolution_y=720
        scene.cycles.samples=14
        scene.render.filepath=str(d/'frames')+'/'
        b.ops.render.render(animation=True)
