import sys, numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'operators'))
from freeform import *
import bpy as b
from mathutils import Vector
out=Path(sys.argv[-1]).resolve();out.mkdir()
b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene;s.render.engine='CYCLES';s.cycles.samples=28;s.cycles.use_denoising=True
prefs=b.context.preferences.addons['cycles'].preferences;prefs.compute_device_type='OPTIX';prefs.get_devices()
for dev in prefs.devices:dev.use=dev.type=='OPTIX'
if any(dev.use for dev in prefs.devices):s.cycles.device='GPU'
s.world=b.data.worlds.new('Studio');s.world.color=(.07,.08,.105)
def mat(name,c,r=.4,metal=0):
 m=b.data.materials.new(name);m.use_nodes=True
 n=m.node_tree.nodes['Principled BSDF'];n.inputs[0].default_value=(*c,1);n.inputs['Roughness'].default_value=r;n.inputs['Metallic'].default_value=metal
 return m
clay=mat('Porcelain',(.61,.49,.39));dark=mat('Basalt',(.017,.025,.046));jade=mat('Celadon',(.025,.23,.21),.24);gold=mat('Champagne',(.8,.44,.14),.24,.78)
hair=[mat('Chestnut',(.033+i*.015,.013+i*.006,.01+i*.004),.48) for i in range(4)]
def obj(name,pair,m,sub=1):
 v,f=pair;me=b.data.meshes.new(name);me.from_pydata(v.tolist(),[],f);me.update()
 ob=b.data.objects.new(name,me);b.context.collection.objects.link(ob);me.materials.append(m)
 me.polygons.foreach_set('use_smooth',[True]*len(f))
 if sub:ob.modifiers.new('Smooth','SUBSURF').render_levels=sub
 return ob
def aim(o,c):o.rotation_euler=(Vector(c)-o.location).to_track_quat('-Z','Y').to_euler()
for xyz,w,size,col in [((-4,-5,6),830,4,(1,.88,.76)),((4,-3,2),380,3,(.79,.89,1)),((1,3,4),960,2,(1,.88,.74))]:
 b.ops.object.light_add(type='AREA',location=xyz);l=b.context.object;l.data.energy=w;l.data.size=size;l.data.color=col;aim(l,(0,0,0))
b.ops.object.camera_add();cam=b.context.object;s.camera=cam;cam.data.type='ORTHO'
s.render.resolution_x=760;s.render.resolution_y=860;s.render.resolution_percentage=100
def render(name,angle=.44,scale=3.85):
 cam.location=(8*np.sin(angle),-8*np.cos(angle),1.1);aim(cam,(0,0,0));cam.data.ortho_scale=scale
 s.render.filepath=str(out/(name+'.png'));b.ops.render.render(write_still=True)
def finish(name):
 b.ops.wm.save_as_mainfile(filepath=str(out/(name+'.blend')),compress=True)
 for ob in list(s.objects):
  if ob.type=='MESH':b.data.objects.remove(ob,do_unlink=True)
a=np.load(Path(__file__).resolve().parents[3]/'experiments/flame-lab/B/mesh.npz')
v=a['neutral'][:,[0,2,1]]*[.01,-.01,.01]+[0,-.5,.09]
f=a['faces'].tolist()
def bust(p):
 ob=obj('Study',(p,f),clay,2);ob.data.materials.append(dark)
 for face in ob.data.polygons:
  if min(face.vertices)>=3931:face.material_index=1
 return ob
c=Cage([-1,-1.3,-1.2],[1,1,1.55],(5,4,6))
for i,x in enumerate(np.linspace(-1,1,5)):
 c.delta[i,:,:,0]=x*np.array([-.1,-.5,-.26,.46,.62,.38])
c.delta[:,:,4:,2]=.42;c.delta[:,:,0:2,2]=.23
p=c(v)
for k in (3931,4477):
 center=v[k:k+546].mean(0)
 p+=(v-center)*(.43*np.exp(-np.sum(((v-center)/[.26,.32,.24])**2,1)))[:,None]
p[:,2]-=.22
ob=bust(p);assert len(ob.data.polygons)==len(f)
render('caricature',.49,4.2);finish('caricature')
bust(v)
rng=np.random.default_rng(44)
center=np.array([0,.04,.45]);rad=np.array([.79,1.07,1.])
def field(p):return (np.linalg.norm((p-center)/rad,axis=-1)-1)*.79
def shell(a,e):return center+rad*[np.sin(a)*np.sin(e),-np.cos(a)*np.sin(e),np.cos(e)]
t=np.linspace(0,1,30)
for i in range(420):
 a=rng.uniform(-np.pi,np.pi);e=rng.uniform(.05,1.14+.9*(1-np.cos(a))/2)
 root=shell(a,e);front=abs(a)<1.14
 if front:
  side=1 if root[0]>.12 else -1
  x=root[0]*.73+side*rng.uniform(.08,.32)
  tip=[x,-1.09+.29*abs(x),rng.uniform(.44,.8)+.22*abs(x)]
  pts=[root,root+[side*.05,-.12,.19],[x*.79,-.85,1.43+rng.uniform(-.14,.22)],[x,-1.15,1.1+rng.uniform(-.13,.16)],tip]
 else:
  pts=[root,shell(a,e+.18)+[0,0,.08],shell(a+.12,min(e+.49,2.15)),shell(a+.18,min(e+.82,2.26))]
 q=path(pts,len(t));q,res=project(q,field,.05+.085*np.sin(np.pi*t))
 assert max(res)<.001
 q[0]=root-(root-center)*.06
 r=(.065+.052*np.sin(t*np.pi))*(1-.994*t**3)*rng.uniform(.65,1.22)
 obj('Lock',sweep(q,r,r*.58,twist=t*rng.uniform(-1,1)),hair[i%4],0)
render('crop',.37,4.4);render('crop-side',1.3,4.4);finish('crop')
a=np.arange(192)*2*np.pi/192
def profile(t):return .45+.57*np.sin(np.pi*t)**1.5+.22*np.cos(2*np.pi*t+.4)+.25*np.sin(2*np.pi*t)
def ring(t,a,r=0):
 radius=profile(t)+.051*np.cos(16*(a-1.6*t))*np.sin(np.pi*t)+r
 return np.stack([radius*np.cos(a),radius*np.sin(a),t*2.7-1.35+0*a],-1)
t=np.linspace(0,1,94)
rings=np.array([ring(x,a) for x in t]+[ring(x,a,-.065) for x in t[::-1]])
v,f=loft(rings);k=len(a);n=len(v)
f.extend([(n-k+i,n-k+(i+1)%k,(i+1)%k,i) for i in range(k)])
obj('Vessel',(v,f),jade)
for i in range(16):
 q=ring(t,i*np.pi/8+1.6*t,.004)
 obj('Inlay',sweep(q,.012,.012),gold)
for h in [0,.025,.974,1]:
 q=ring(h,np.linspace(0,2*np.pi,160),.002)
 obj('Rim',sweep(q,.018,.018),gold)
for side in [-1,1]:
 q=path([[side*.73,0,.94],[side*1.19,0,1.09],[side*1.3,0,.64],[side*.84,0,-.26]])
 q=attach(q,*[ring((y+1.35)/2.7,0 if side>0 else np.pi,-.03) for y in (.94,-.26)])
 obj('Handle',sweep(q,.081,.042,twist=np.linspace(0,2,len(q))),gold)
render('vessel',.24);finish('vessel')
