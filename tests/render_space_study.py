import bpy as b,numpy as np,sys
from pathlib import Path
from mathutils import Vector
d=Path(sys.argv[-1]).resolve();z=np.load(d/'geometry.npz')
b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene;s.render.engine='CYCLES';s.cycles.samples=12;s.cycles.use_denoising=True
s.world=b.data.worlds.new('Studio');s.world.color=(.09,.106,.14)
s.render.resolution_x=1800;s.render.resolution_y=570;s.render.resolution_percentage=100
b.ops.object.camera_add(location=(0,-10,0));cam=b.context.object;s.camera=cam;cam.rotation_euler=(np.pi/2,0,0);cam.data.type='ORTHO';cam.data.ortho_scale=12.6
for i,key in enumerate(['initial','outline','combined','target']):
 me=b.data.meshes.new(key);me.from_pydata(z[key].tolist(),[],z['faces'].tolist());me.update()
 ob=b.data.objects.new(key,me);b.context.collection.objects.link(ob);ob.location.x=(i-1.5)*3.1;ob.rotation_euler.z=-np.radians(53)
 me.polygons.foreach_set('use_smooth',[True]*len(me.polygons))
 m=b.data.materials.new(key);m.use_nodes=True;me.materials.append(m)
 bs=m.node_tree.nodes['Principled BSDF'];bs.inputs[0].default_value=(.07,.37,.34,1) if i==2 else (.44,.45,.5,1);bs.inputs['Roughness'].default_value=.32
for loc,e in [((0,-4,6),1350),((0,4,3),1700)]:
 b.ops.object.light_add(type='AREA',location=loc);o=b.context.object;o.data.energy=e;o.data.shape='RECTANGLE';o.data.size=15;o.data.size_y=3;o.rotation_euler=(-o.location).to_track_quat('-Z','Y').to_euler()
s.render.filepath=str(d/'comparison.png')
b.ops.wm.save_as_mainfile(filepath=str(d/'study.blend'))
b.ops.render.render(write_still=True)
