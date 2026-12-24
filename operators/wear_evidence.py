"""Recover a pair of garment charts from cropped views of a dark sleeveless outer layer."""
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from operators.reference_bake import material_fields
from operators.portrait_run.surface_pass import model_paths,session
from operators.surface_edit.relief import moge_geometry


def read(base,record,size):
    from PIL import Image,ImageOps
    with Image.open((base/record['image']).resolve()) as im:
        image=ImageOps.exif_transpose(im).convert('RGB')
        if 'crop' in record:image=image.crop(record['crop'])
        return np.array(image.resize(size,Image.Resampling.LANCZOS))


def mask(rgb):
    """Estimate boundaries from scanline support. Close insignia holes inside cloth."""
    h,w=rgb.shape[:2]
    r,g,b=rgb.astype(float).transpose(2,0,1)
    value=rgb.mean(2)
    neutral=(value<96)&(r-b<13)
    neutral=cv2.morphologyEx(neutral.astype('uint8'),cv2.MORPH_CLOSE,np.ones((9,9),'u1'))
    n,ids,stats,_=cv2.connectedComponentsWithStats(neutral)
    mask=ids==1+stats[1:,4].argmax()
    # Lower side edges may touch a prop. Stop at the first long neutral gap.
    x,y=np.meshgrid(np.arange(w),np.arange(h))
    valid=mask.sum(0)>.045*h
    if valid.sum()<.45*w:raise ValueError('Insufficient support for outerwear')
    edge=mask.argmax(0)
    edge=gaussian_filter1d(np.interp(np.arange(w),np.where(valid)[0],edge[valid]),w*.009)
    # Only suppress background connected to the top border.
    support=(y>=edge)&mask
    full=gaussian_filter1d(support.sum(1).astype(float),h*.013)
    bridge=np.flatnonzero(full>.64*w)
    if not len(bridge):raise ValueError('No chest region')
    neck=int(bridge[0])
    low=mask.copy()
    low[:neck]=False
    # The body of the garment must be a continuous region.
    ll=low.argmax(1);rr=w-1-low[:,::-1].argmax(1)
    for k in (ll,rr):
        k[:neck]=k[neck]
    left,right=[gaussian_filter1d(a.astype(float),h*.019) for a in (ll,rr)]
    top=(y>=edge)&(y<neck)
    area=(y>=neck)&(x>=left[:,None])&(x<=right[:,None])
    area=(area|top)&(y>=edge)
    area&=cv2.dilate(area[:,::-1].astype('uint8'),np.ones((5,9),'u1')).astype(bool)
    return area,neck


def hardware(rgb,region):
    """Find enclosed isolated bright fittings, rejecting fine seams and boundary spill."""
    lum=rgb.mean(2)
    active=(lum>max(88,np.percentile(lum[region],96)))&region
    ids=cv2.connectedComponentsWithStats(active.astype('u1'))[1]
    result=np.zeros(region.shape,'u1')
    inside=distance_transform_edt(region)
    for k,area in enumerate(np.bincount(ids.ravel())):
        if k==0 or not .001<area/region.sum()<.03:continue
        ys,xs=np.where(ids==k)
        if np.ptp(xs)>np.ptp(ys):continue
        if inside[ys,xs].min()<6 or area/((np.ptp(xs)+1)*(np.ptp(ys)+1))<.44:continue
        contour=max(cv2.findContours((ids==k).astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
        cv2.drawContours(result,[contour],-1,1,-1)
    return result


def register(low,detail,region):
    """Dense OpenCV correspondence with forward/backward occlusion rejection."""
    h,w=low.shape[:2]
    y,x=np.indices((h,w),'f')
    a,b=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (low,detail)]
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    u=flow.calc(a,b,None)
    v=flow.calc(b,a,None)
    def warp(im):
        return cv2.remap(im,x+u[:,:,0],y+u[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    error=np.linalg.norm(u+warp(v),axis=2)
    new=warp(detail)
    trust=np.exp(-error/12)*np.clip(1-np.abs(new.astype(float)-low).mean(2)/65,0,1)
    trust=cv2.GaussianBlur((trust*region).astype('f'),(0,0),3)
    return (low+trust[:,:,None]*(new.astype(float)-low)).clip(0,255).astype('u1'),trust


def prepare(base,recipe,out):
    if recipe['tone']!='dark':raise ValueError('Supply a dark outer layer')
    size=(576,768)
    depth=session(model_paths()[0])
    for tag in ('front','back'):
        rgb=read(base,recipe[tag],size)
        region,neck=mask(rgb)
        if tag=='front' and 'detail' in recipe:
            rgb,trust=register(rgb,read(base,recipe['detail'],size),region)
            cv2.imwrite(str(out/'agreement.png'),np.uint8(trust*255))
        if tag=='back':rgb=rgb[:,::-1].copy();region=region[:,::-1].copy()
        metal=hardware(rgb,region)
        cv2.imwrite(str(out/(tag+'-mask.png')),region.astype('u1')*255)
        print(tag,'bridge',neck,flush=True)
        field=moge_geometry(depth,rgb,tokens=1200,mirror=True)
        valid=field['confidence']*region
        tone=np.median(rgb[region],axis=0)/255.
        info=material_fields(rgb,region,field['normals'],valid,tone=tone)
        nearest=distance_transform_edt(~region,return_indices=True,return_distances=False)
        # Blend normalized radiance with registered color to keep graphic markings.
        color=np.clip((.64*rgb/255+.36*info[:,:,:3]),0,1)
        color=color[tuple(nearest)]
        cv2.imwrite(str(out/(tag+'-color.png')),np.uint8(255*color[:,:,::-1]))
        cv2.imwrite(str(out/(tag+'-height.png')),np.uint8(255*info[:,:,4].clip(0,1)))
        cv2.imwrite(str(out/(tag+'-rough.png')),np.uint8(255*info[:,:,3].clip(0,1)))
        np.savez_compressed(out/(tag+'.npz'),region=region,neck=neck,metal=metal,height=info[:,:,4],**field)

