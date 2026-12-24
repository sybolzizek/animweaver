"""Recover articulated widths from original weighted anatomy, then register limb views."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter,gaussian_filter1d,map_coordinates
from .mh_core import read_core
from .soft_motion import skin


def refit(scan,core,targets):
    raw,faces,bones,w=read_core(core,targets)
    xyz=scan['xyz']
    if raw.shape!=xyz.shape:raise ValueError('Core and capture topology differ')
    spine=w['spine01']+w['spine02']
    ids=spine>.55
    # Isotropic rest transfer, robust to any local pose edits on exposed limbs.
    for _ in range(3):
        a=raw[ids];b=xyz[ids]
        factor=np.sum((a-a.mean(0))*(b-b.mean(0)))/np.sum((a-a.mean(0))**2)
        shift=np.median(b-a*factor,0)
        diff=np.linalg.norm(xyz-raw*factor-shift,axis=1)
        ids=ids&(diff<=np.percentile(diff[ids],85)+1.e-5)
    if factor<=0 or ids.sum()<20:raise ValueError('Need common spine landmarks')
    rest=raw*factor+shift
    fixed=xyz.copy()
    support={}
    for suffix in ['.R','.L']:
        pivot=bones['upperarm01'+suffix][1]*factor+shift
        tip=bones['upperarm02'+suffix][2]*factor+shift
        anchor=np.average(xyz,weights=w['lowerarm01'+suffix],axis=0)
        rot=Rotation.align_vectors([(anchor-pivot)/np.linalg.norm(anchor-pivot)],[(tip-pivot)/np.linalg.norm(tip-pivot)])[0].as_matrix()
        transform=np.eye(4)
        transform[:3,:3]=rot;transform[:3,3]=pivot-rot@pivot
        region=w['upperarm01'+suffix]+w['upperarm02'+suffix]
        joint=w['shoulder01'+suffix]
        weight=np.clip(region+w['lowerarm01'+suffix]+w['lowerarm02'+suffix],0,1)
        posed=skin(rest,np.stack([np.eye(4),transform]),np.stack([1-weight,weight],1))
        mix=np.clip((weight+joint)*2,0,1)[:,None]
        fixed+=mix*(posed-xyz)
        support[suffix]=(pivot,pivot+rot@(tip-pivot),region+joint)
    return fixed,support


def wrap_coordinates(p,axis):
    a,b,region=axis
    length=np.linalg.norm(b-a)
    u=(b-a)/length
    front=np.array([0,-1.,0]);front-=front.dot(u)*u;front/=np.linalg.norm(front)
    side=np.cross(u,front)*(-np.sign(a[0]))
    t=(p-a)@u
    l,r=np.percentile(t[region>.55],[1,99])
    q=p-a
    x=q@side;y=q@front
    angle=np.arctan2(x,y)
    return np.stack([angle,(t-l)/(r-l)],1)


def register_charts(base,recipe,out):
    from PIL import Image
    # Each view is annotated only with a crop; the surface comes from the anatomical mesh.
    h,w=696,1024
    angle=np.linspace(-np.pi/2,1.5*np.pi,w)[None,:]
    total=np.zeros((h,w));rgb=np.zeros((h,w,3));coat=np.zeros((h,w))
    for tag,bearing in [('upper',0),('side',np.pi/2),('rear',np.pi)]:
        d=recipe[tag]
        im=Image.open(base/d['image']).convert('RGB').crop(d['crop']).rotate(d.get('rotation',0),resample=Image.Resampling.BICUBIC)
        if 'trim' in d:im=im.crop(d['trim'])
        v=np.asarray(im.resize((320,h),Image.Resampling.LANCZOS),'f')/255
        # Suppress the exposed skin and source background at the upper joint.
        rr,g,b=v.transpose(2,0,1)
        epidermis=(rr-b>.083)&(g>b)&(rr>.34)&(g>.21)
        n,cc,stats,_=cv2.connectedComponentsWithStats(epidermis.astype('u1'))
        skinmask=((stats[:,4]>h*3)&(stats[:,1]<.21*h))[cc]&(cc!=0)
        weight=np.maximum(0,np.cos(angle-bearing))**4
        if tag=='upper':weight*=1.65
        u=(.5+.479*np.sin(angle-bearing))*319
        rows=np.arange(h)[:,None]*np.ones_like(u)
        cols=np.broadcast_to(u,rows.shape)
        sample=lambda field:map_coordinates(field,[rows,cols],order=1,mode='nearest')
        color=np.stack([sample(k) for k in (rr,g,b)],-1)
        valid=sample(gaussian_filter((~skinmask).astype(float),3))
        rgb+=color*weight[:,:,None]
        coat+=valid*weight
        total+=weight
    rgb/=np.maximum(.001,total[:,:,None]);coat/=np.maximum(.001,total)
    # Keep the chart open at the unobserved medial side.
    m=(coat>.54)&(total>.023)
    m=cv2.morphologyEx(m.astype('u1'),cv2.MORPH_CLOSE,np.ones((15,13),'u1'))
    lum=rgb.mean(2)
    detail=lum-gaussian_filter(lum,6)
    rough=np.clip(.48-lum*.32,.17,.52)
    maps={'RGB':rgb[:,:,::-1],'Relief':np.clip(.5+detail*1.42,0,1),'Rough':rough,'Support':m}
    for key,val in maps.items():cv2.imwrite(str(out/(key+'.png')),np.uint8(np.clip(val,0,1)*255))

