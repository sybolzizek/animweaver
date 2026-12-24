"""Revolve a measured capped cylinder and attach a wind-driven emissive plume."""
import bpy
import numpy as np
from mathutils import Vector

def finish(name,color,metal,rough):
    mat=bpy.data.materials.new(name);mat.use_nodes=True
    p=mat.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(*color,1)
    p.inputs['Metallic'].default_value=metal;p.inputs['Roughness'].default_value=rough
    return mat

def revolve(parent,name,z,r,material,*,bevel=0):
    theta=np.arange(48)*np.pi/24
    p=np.stack(np.broadcast_arrays(np.outer(r,np.cos(theta)),np.outer(r,np.sin(theta)),np.asarray(z)[:,None]),2).reshape(-1,3)
    f=[(i+j,i+(j+1)%48,i+(j+1)%48+48,i+j+48) for i in range(0,len(p)-48,48) for j in range(48)]
    f.extend([tuple(reversed(range(48))),tuple(range(len(p)-48,len(p)))])
    me=bpy.data.meshes.new(name);me.from_pydata(p,[],f);me.materials.append(material)
    me.polygons.foreach_set('use_smooth',np.array([True]*(len(f)-2)+[False,False]))
    ob=bpy.data.objects.new(name,me);bpy.context.scene.collection.objects.link(ob);ob.parent=parent
    if bevel:
        m=ob.modifiers.new('Edge radius','BEVEL');m.width=bevel;m.segments=3
        ob.modifiers.new('Face finish','WEIGHTED_NORMAL')
    return ob

def burner(parent,data):
    root=bpy.data.objects.new('Pocket ignition',None);bpy.context.scene.collection.objects.link(root);root.parent=parent
    h=float(data['height']);r,f=data['profile'];r*=h
    red=finish('Captured enamel',data['tint']**2.2,.38,.23)
    nickel=finish('Nickel',(.22,.19,.17),.91,.24)
    dark=finish('Graphite',(.018,.012,.01),.65,.34)
    cut=h*(.5-f)
    revolve(root,'Enamel barrel',[-h/2,cut],[r,r],red,bevel=.09*r)
    revolve(root,'Heat shield',[cut,h/2],[r*.99,r*.99],nickel,bevel=.065*r)
    for i in range(4):
        z=cut+(h/2-cut)*(.37+i*.14)
        revolve(root,'Vent',[z,z+r*.14],[r*1.01]*2,dark)
    revolve(root,'Burner',[h/2,h/2+r*.28],[r*.73,r*.68],dark,bevel=r*.05)
    t=np.linspace(0,1,28)
    for name,color,strength,width,length in [('Aura',(1,.18,.013),9,.69,4.4),('Core',(1,.62,.15),32,.73,2.5)]:
        mat=bpy.data.materials.new(name);mat.use_nodes=True
        g=mat.node_tree
        glow=g.nodes.new('ShaderNodeEmission');glow.inputs[0].default_value=(*color,1);glow.inputs[1].default_value=strength
        add=g.nodes.new('ShaderNodeAddShader')
        g.links.new(glow.outputs[0],add.inputs[0]);g.links.new(g.nodes.new('ShaderNodeBsdfTransparent').outputs[0],add.inputs[1])
        g.links.new(add.outputs[0],g.nodes.get('Material Output').inputs[0])
        plume=revolve(root,name,t*r*length,width*r*np.sqrt(t+.04)*(1.01-t)**.82*1.68,mat)
        plume.location.z=h/2+r*.24
        plume.visible_shadow=False
        plume.shape_key_add(name='Steady')
        key=plume.shape_key_add(name='Airflow');key.slider_min=-1
        for v in key.data:v.co.x+=r*length*(v.co.z/(length*r))**1.85*.74
    return root


def rolled(parent, collar, direction, *, length=.084, radius=.00385, grip=.009,
           filter_length=.024, char=.005):
    """A metric rolled paper prop with a broken ash collar and an ember socket.

    Collar and direction are in parent coordinates. Return world-space socket
    via the tip empty. Paired with contact_dock.crease for a lip hold.
    """
    from .asset_patina import microfinish
    if not 0 < grip < filter_length < length-char or min(radius,char) <= 0:
        raise ValueError('Invalid rolled paper dimensions')
    scale = parent.matrix_world.to_scale()
    if min(scale) <= 0 or max(scale)/min(scale)>1.001 or not Vector(direction).length:
        raise ValueError('Need a nonzero direction and uniform attachment scale')
    def socket(name, base):
        ob = bpy.data.objects.new(name,None)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent=base
        ob.empty_display_size=radius
        return ob
    owner=socket('Rolled paper',parent)
    owner.location=collar
    owner.rotation_mode='QUATERNION'
    owner.rotation_quaternion=Vector(direction).to_track_quat('Z','Y')
    owner.scale=(1/scale.x,)*3
    start=-grip
    shoulder=filter_length-grip
    end=length-grip
    r=radius
    def stock(name,base,col,scale,height):
        mat=finish(name,base,0,.74)
        return microfinish(mat,scale=scale,colors=[(.24,base),(.74,col)],
                           roughness=[(.2,.56),(.8,.87)],metallic=[(0,0),(1,0)],
                           height=height,grain=(.8,.8,1.7))
    cork=stock('Toasted cork',(.17,.046,.012),(.81,.41,.09),630,.000078)
    paper=stock('Rice paper',(.44,.368,.29),(.89,.825,.68),236,.000047)
    soot=stock('Burned paper',(.036,.016,.009),(.36,.27,.22),860,.00035)
    gold=finish('Foil',(.57,.29,.094),.68,.26)
    coal=finish('Glowing charcoal',(.07,.018,.005),0,.91)
    tree=coal.node_tree
    p=tree.nodes.get('Principled BSDF')
    p.inputs['Emission Color'].default_value=(1,.062,.002,1)
    noise=tree.nodes.new('ShaderNodeTexNoise')
    coord=tree.nodes.new('ShaderNodeTexCoord')
    tree.links.new(coord.outputs['Object'],noise.inputs['Vector'])
    noise.inputs['Scale'].default_value=1730
    noise.inputs['Detail'].default_value=4
    gain=tree.nodes.new('ShaderNodeMapRange')
    gain.inputs['From Min'].default_value=.42
    gain.inputs['From Max'].default_value=.69
    gain.inputs['To Max'].default_value=14
    tree.links.new(noise.outputs[0],gain.inputs[0])
    tree.links.new(gain.outputs[0],p.inputs['Emission Strength'])
    revolve(owner,'Cork',[start,shoulder],[r,r],cork,bevel=.00011)
    for offset,width in [(.0024,.00018),(.0015,.00057)]:
        revolve(owner,'Leaf',[shoulder-offset,shoulder-offset+width],[r*1.009]*2,gold)
    revolve(owner,'Wrapper',[shoulder,end-char],[r*.994]*2,paper,bevel=.000054)
    revolve(owner,'Carbon',[end-char*1.14,end-char*.83,end-char*.5,end-.00026],
            [r,r*1.03,r*.968,r*.86],soot)
    rim=revolve(owner,'Ember',[end-char*.58,end-char*.25,end],[r*.969,r*.941,r*.79],coal)
    for v in rim.data.vertices:
        a=np.arctan2(v.co.y,v.co.x)
        v.co.z+=char*(.066*np.sin(7*a)+.045*np.sin(13*a+.22))
    tip=socket('Contact end',owner)
    tip.location.z=end
    bpy.context.view_layer.update()
    return owner,tip

def perforated_shroud(part, *, rows=2, vents=12):
    """Rebuild the visible lighter sleeve from the original cylinder gauge.
    Leave an actual annular cavity, drill ports and retain the dark inner tube.
    """
    import math
    from .asset_structure import turn,polar,cut
    from .asset_patina import microfinish
    if rows<1 or vents<4:raise ValueError("Positive row count and at least four vents")
    parent=part.parent
    coords=np.array([v.co[:] for v in part.data.vertices])
    r=float(np.median(np.linalg.norm(coords[:,:2],axis=1)))
    bot,top=coords[:,2].min(),coords[:,2].max()
    height=top-bot
    if height<=0 or r<=0:raise ValueError('Degenerate shield')
    for ob in parent.children:
        if ob==part or ob.name.partition('.')[0]=='Vent':
            ob.hide_render=True
            ob.hide_set(True)
    mat=part.active_material.copy()
    microfinish(mat,scale=24,colors=[(.09,(.073,.068,.063)),(.84,(.305,.282,.238))],
                roughness=[(.11,.14),(.77,.38)],metallic=[(0,.89),(1,.97)],height=.000013,grain=(1,1,22))
    metal=finish('Rolled brass',(.42,.178,.046),.89,.193)
    interior=finish('Soot',(.008,.005,.004),.14,.75)
    def sleeve(label,lo,hi,w,size,material,bevel):
        return turn(label,[(size-w,lo),(size,lo),(size,hi),(size-w,hi)],material,
                    parent=parent,radius=bevel,segments=96)
    tube=sleeve('Wind guard',bot,top,.12*r,r,mat,.019*r)
    revolve(parent,'Grate',[bot,top],[r*.74]*2,interior)
    sleeve('Rolled lip',top-.1*r,top+.02*r,.22*r,r*1.03,metal,.02*r)
    sleeve('Binding',bot-.03*r,bot+.12*r,.23*r,r*1.04,metal,.023*r)
    sleeve('Fillet',bot+.2*r,bot+.242*r,.16*r,r*1.01,mat,.009*r)
    d=min(.61*r*math.pi/vents,height*.208/rows)
    bit=revolve(None,'Piercing',[-.29*r,.29*r],[d,d],interior)
    bit.rotation_euler.y=math.pi/2
    bpy.context.view_layer.update()
    frames=[]
    for i in range(rows):
        z=bot+height*(.34+.49*(i+.5)/rows)
        frames.extend(polar(vents,r*.94,phase=(i%2)*math.pi/vents,z=z))
    cut(tube,bit,frames)
    bpy.data.objects.remove(bit,do_unlink=True)
    return tube


def gradient_flame(ob,stops,*,power):
    """Replace constant radiance by a temperature gradient and edge falloff."""
    from .look_response import node
    tree=ob.active_material.node_tree
    em=next(n for n in tree.nodes if n.type=='EMISSION')
    axis=node(tree,'SeparateXYZ',Vector=node(tree,'TexCoord').outputs['Generated']).outputs['Z']
    hues=node(tree,'ValToRGB',Fac=axis)
    ramp=hues.color_ramp
    ramp.elements.remove(ramp.elements[1])
    for i,(stop,rgb) in enumerate(stops):
        element=ramp.elements.new(stop) if i else ramp.elements[0]
        element.position=stop
        element.color=(*rgb,1)
    angle=node(tree,'LayerWeight',Blend=.5)
    intensity=node(tree,'MapRange')
    intensity.inputs['To Min'].default_value=power
    intensity.inputs['To Max'].default_value=power*.024
    tree.links.new(angle.outputs['Facing'],intensity.inputs[0])
    tree.links.new(hues.outputs[0],em.inputs[0])
    tree.links.new(intensity.outputs[0],em.inputs[1])

