"""Paired torso charts draped on scan sections. No character-specific vertices."""
import numpy as np
from scipy.ndimage import gaussian_filter as blur,gaussian_filter1d,map_coordinates,distance_transform_edt
from scipy.spatial import cKDTree
from operators.mh_core import read_core
from operators.muscle_volume import section_response


def smooth(x):
    t=np.clip(x,0,1)
    return t*t*(3-2*t)


def anatomy(core,scan):
    _,faces,bones,w=read_core(core)
    xyz=scan['xyz']
    if len(xyz)!=len(w['spine01']):raise ValueError('Need matching MakeHuman core topology')
    def center(name):return np.average(xyz,weights=w[name],axis=0)
    # Only keep vertices actually supporting triangles within the shoulder capture.
    valid=np.isfinite(scan['sections'][0]).any(1)
    inside=(xyz[:,2]<scan['z'][valid].max()+.01)&(xyz[:,2]>scan['z'][valid].min()-.01)
    motion=scan['tilt']-scan['tilt'][0]
    frames=len(motion)
    I=np.repeat(np.eye(4)[None],frames,axis=0)
    sides=[]
    for side in ('.R','.L'):
        collar,deltoid,arm=[center(k+side) for k in ['clavicle','shoulder01','upperarm01']]
        direction=deltoid-collar
        pivot=collar-direction
        # Inherit shoulder counterrotation from the performed neck roll.
        rot=I.copy()
        from scipy.spatial.transform import Rotation
        rot[:,:3,:3]=Rotation.from_rotvec(np.outer(-motion*.48,[0,1,0])).as_matrix()
        rot[:,:3,3]=pivot-rot[:,:3,:3]@pivot
        weight=np.clip(.55*w['clavicle'+side]+w['shoulder01'+side]+w['upperarm01'+side]+w['upperarm02'+side],0,1)
        ids=np.where((weight>.005)&inside)[0]
        weights=np.stack([1-weight[ids],weight[ids]],1)
        radial,drive,length=section_response(xyz[ids],weights,np.stack([I,rot],1),axis=arm-pivot)
        # Transfer the measured sectional response to independent surface samples.
        corr=np.zeros_like(xyz)
        corr[ids]=radial*weight[ids,None]
        sides.append((deltoid,weight,rot,corr,drive))
    return inside,sides


def section_fit(scan,chest,width,mask,neck,field,face,nx=145,ny=191):
    h,w=mask.shape
    scale=scan['scale']
    sx,z=scan['x'],scan['z']
    sections=scan['sections']
    u=np.linspace(0,1,nx)
    v=np.linspace(0,1,ny)
    x=(u-.5)*width+chest[0]
    mask=blur(mask.astype(float),w*.009)>.50
    first=np.where(mask.any(0),mask.argmax(0),h)
    # Extend observed strap columns to the common seam. Other columns stay open.
    straps=first<neck*.84
    first=np.where(straps,0,first)
    first=gaussian_filter1d(first.astype(float),w*.009)
    top=np.interp(u*(w-1),np.arange(w),first)
    top=np.clip(np.rint(top/h*(ny-1)),0,ny).astype(int)
    c,r=np.meshgrid(u*(w-1),v*(h-1))
    mask2=map_coordinates(mask.astype(float),[r,c],order=1)>.48
    visible=(np.arange(ny)[:,None]>=top[None,:])&(mask2|(r<neck))
    # Convert each observed chord into a smooth meridian around the body surface.
    k=np.clip(np.round((x-sx[0])/(sx[-1]-sx[0])*(len(sx)-1)).astype(int),0,len(sx)-1)
    shell=sections[face][:,k]
    start=np.argmax(np.isfinite(shell),0)
    apex=gaussian_filter1d(z[start],3)
    center=gaussian_filter1d(np.nanmean(sections[:,start,k],0),3)
    collar=np.median(apex[(top==0)]) if np.any(top==0) else np.median(apex)
    bottom=max(z[np.isfinite(sections[face]).any(1)].min()+scale*.06,collar-width*h/w)
    # Neckline depth derives from the measured front chart on both faces.
    lift=1-smooth(np.maximum(0,apex-collar)/(.26*scale))
    crown=apex*lift+collar*(1-lift)
    crown=np.where(top==0,apex,crown)
    zv=crown[None,:]+v[:,None]*(bottom-crown[None,:])
    sgn=2*face-1
    pos=np.zeros((ny,nx))
    for i in range(nx):
        ids=np.isfinite(shell[:,i])
        if ids.sum()<5:raise ValueError('Insufficient body coverage')
        pos[:,i]=np.interp(-zv[:,i],-z[ids],shell[ids,i])
    pos=blur(pos,(2.8,2.2))
    gap=.065*scale
    # Use confidence-gated relative relief only, never scene depth as thickness.
    d=map_coordinates(field['depth'],[r,c],order=1)
    trust=map_coordinates(field['confidence'],[r,c],order=1)
    relief=blur(d,6)-blur(d,1.2)
    relief=np.clip(relief/max(1.e-6,np.std(relief[visible])),-2,2)*trust*.012*scale
    relief+=map_coordinates(field['height']-.5,[r,c],order=1)*scale*.027
    pos+=sgn*(gap+relief)
    a=smooth(v[:,None]/.074)
    pos=center[None,:]+(pos-center[None,:])*np.sqrt(np.sqrt(a))
    zv+=gap*(1-a)
    points=np.stack([np.broadcast_to(x,pos.shape),pos,zv],2)
    uv=np.stack([c/(w-1),1-r/(h-1)],2)
    return points,visible,uv


def build(folder,recipe,source):
    from .wear_evidence import hardware
    from PIL import Image
    scan=np.load(source/'support.npz')
    good,sides=anatomy((folder/recipe['core']).resolve(),scan)
    width=np.linalg.norm(sides[0][0]-sides[1][0])
    chest=np.mean([s[0] for s in sides],0)
    result=dict(tilt=scan['tilt'],frames=scan['frames'],width=width,
                xyz=scan['xyz'][good],scale=scan['scale'])
    for i,(_,weight,rot,corr,drive) in enumerate(sides):
        result['weight'+str(i)]=weight[good]
        result['corr'+str(i)]=corr[good]
        result['rotation'+str(i)]=rot
        result['drive'+str(i)]=drive
    sheets=[]
    for i,tag in enumerate(['front','back']):
        a=np.load(source/(tag+'.npz'))
        p,m,uv=section_fit(scan,chest,width,a['region'],int(a['neck']),a,i)
        sheets.append((p,m,uv))
        if recipe[tag].get('hardware'):
            mask=hardware(np.array(Image.open(source/(tag+'-color.png'))),a['region'])
            result[tag+'Metal']=map_coordinates(mask.astype(float),[(1-uv[:,:,1])*(len(mask)-1),uv[:,:,0]*(mask.shape[1]-1)],order=1)>.5
    # Both charts meet along identical sampled shoulder arcs.
    seam=sheets[0][1][0]&sheets[1][1][0]
    for i,tag in enumerate(['front','back']):
        p,m,uv=sheets[i]
        m[0]=seam
        result[tag+'Points']=p
        result[tag+'Mask']=m
        result[tag+'UV']=uv
    if not seam.any():raise ValueError('Shoulder bands do not overlap')
    np.savez_compressed(source/'wear.npz',**result)

