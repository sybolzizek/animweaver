"""Reference-driven free-hanging grooms. Coordinates are Z-up, front -Y;
solve in units of 1/0.6 interpupillary distances, with origin at eye height."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, gaussian_filter, distance_transform_edt, map_coordinates
from .hair_locks import resample_guide
from .multiview_groom import HairView
from .fiber import curl_layers
from .hair_locks import lock_bundle
from .rain_groom import rain_groom


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def normalize(p):
    return p/np.maximum(1e-8, np.linalg.norm(p,axis=-1,keepdims=True))


def bounds(mask,axis=1):
    """Smoothed outer support, interpolating empty scan lines."""
    m = mask if axis==1 else mask.T
    y = np.flatnonzero(m.sum(1)>3)
    if len(y)<12:
        raise ValueError('Insufficient hair mask')
    return np.stack([gaussian_filter1d(np.interp(np.arange(len(m)),y,x[y]),3)
                     for x in [m.argmax(1),m.shape[1]-1-m[:,::-1].argmax(1)]])


def ext(mask):
    y,x = np.where(mask)
    if len(y)<12:
        raise ValueError('No reliable landmark; supply an aligned reference with visible eyes and nose')
    return np.percentile([x,y],[.6,99.4],axis=1).T


def observe(files,scalp,out,parser):
    import cv2
    from .portrait_run.surface_pass import infer_labels
    im,seg,mask={}, {}, {}
    for tag,path in files.items():
        rgb = cv2.imread(str(path))
        if rgb is None:
            raise ValueError('Unreadable reference: '+str(path))
        rgb = cv2.resize(rgb,(512,512),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
        labels = infer_labels(parser,rgb).argmax(2)
        m = labels==13
        n,cc,stats,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
        valid=stats[:,4]>260
        valid[0]=False
        m=valid[cc]
        if tag=='side' and ext(labels==2)[0].mean()>ext(m)[0].mean():
            rgb,labels,m=[a[:,::-1].copy() for a in (rgb,labels,m)]
        im[tag],seg[tag],mask[tag]=rgb,labels,m
        cv2.imwrite(str(out/(tag+'_mask.png')),m.astype('uint8')*255)
    face=seg['front']
    eye=np.array([ext(face==k).mean(1) for k in (4,5)])
    cx,cz=eye.mean(0)
    px=abs(eye[0,0]-eye[1,0])/.6
    if not 65<px<360:
        raise ValueError('Need frontal face with separated eyes')
    front=mask['front']
    fx,fz=ext(front)
    # Calibrate vertical scale independently for non-square input crops.
    mouth=ext(np.isin(face,[11,12]))[1].mean()
    pz=np.clip((mouth-cz)/.765,px*.62,px*1.5)
    cap=max(float(scalp['top'])+.085,(cz-fz[0])/pz)
    cap=min(float(scalp['top'])+.32,cap)
    # The two image halves are allowed different volumes and lengths.
    mats={'front':np.array([[px,0,0,cx],[0,0,-pz,cz]])}
    side=mask['side']; sx,sz=ext(side)
    nose=ext(seg['side']==2)[0][0]
    chin=ext(np.isin(seg['side'],[11,12]))[1].mean()
    sy=(chin-sz[0])/(cap+.765)
    # Side images can be at a different magnification.
    sp=np.clip((sx[1]-nose)/(1.38-float(scalp['nose'])),.79*sy,1.26*sy)
    mats['side']=np.array([[0,sp,0,nose-sp*float(scalp['nose'])],[0,0,-sy,sz[0]+sy*cap]])
    if 'back' in mask:
        bx,bz=ext(mask['back'])
        bp=px*np.ptp(bx)/np.ptp(fx)
        mats['back']=np.array([[-bp,0,0,bx.mean()],[0,0,-bp,bz[0]+bp*cap]])
    # Locate the high-luminance seam within the central band of the top image.
    part=0.
    seam=np.zeros(24)
    if 'top' in im:
        tm=mask['top'];tx,tz=ext(tm)
        scale=np.ptp(tx)*px/np.ptp(fx)
        luma=im['top'].mean(2)
        col=np.arange(512)
        region=(col>tz[0]+.21*np.ptp(tz))&(col<tz[0]+.60*np.ptp(tz))
        contrast=luma-gaussian_filter(luma,(2,15))
        score=np.median(np.where(tm[region],contrast[region],-10),axis=0)
        score=gaussian_filter1d(score,3)-8*((col-tx.mean())/np.ptp(tx))**2
        score[abs(col-tx.mean())>.27*np.ptp(tx)]=-100
        if score.max()>1:
            part=float((score.argmax()-tx.mean())/scale)
            rows=gaussian_filter(contrast[region],(5,2))
            # Top reference faces down. Follow the bright ridge near its global median.
            ridge=np.argmax(rows-18*((col-score.argmax())/(.096*scale))**2,axis=1)
            seam=np.interp(np.linspace(0,len(rows)-1,24),np.arange(len(rows)),
                           gaussian_filter1d((ridge-tx.mean())/scale,3)[::-1])
    hairline=(cz-ext(face==1)[1][0])/pz
    pigment=im['front'][front].mean(1)
    views={k:HairView(im[k],mask[k],M) for k,M in mats.items()}
    return mask,views,dict(part=part,seam=seam.tolist(),cap=float(cap),hairline=float(hairline),
                           tone=float(np.median(pigment)),matrices={k:M.tolist() for k,M in mats.items()})


class Shell:
    def __init__(self,scalp):
        r=scalp['radius']
        if np.isfinite(r).mean()<.75:raise ValueError('Invalid head surface')
        self.r=gaussian_filter(r[tuple(distance_transform_edt(~np.isfinite(r),return_indices=True)[1])],1.5)
        self.pivot=np.array([0,0,.19])
        self.top=float(scalp['top'])

    def distance(self,d):
        phi=np.arccos(np.clip(d[...,2],-1,1))
        az=np.arctan2(d[...,0],-d[...,1])
        return map_coordinates(self.r,[phi*(len(self.r)-1)/2.14,(az/np.pi+1)*.5*(self.r.shape[1]-1)],
                               order=1,mode='nearest')

    def clear(self,q,margin):
        v=q-self.pivot
        d=normalize(v)
        w=smooth((q[...,2]+.31)/.34)
        push=np.maximum(0,self.distance(d)+margin-np.linalg.norm(v,axis=-1))
        return q+d*(push*w)[...,None]


def profile(mask,M):
    """Measure each vertical half of the silhouette, rejecting isolated pixels."""
    low,high=bounds(mask)
    floor=bounds(mask,axis=0)[1]
    def sample(arr,k):
        return np.interp(k,np.arange(len(arr)),arr)
    def edges(z):
        v=z*M[1,2]+M[1,3]
        return [(sample(a,v)-M[0,3])/np.linalg.norm(M[0,:3]) for a in [low,high]]
    def hem(x):
        u=x*np.linalg.norm(M[0,:3])+M[0,3]
        return (sample(floor,u)-M[1,3])/M[1,2]
    return edges,hem


def solve(scalp,masks,views,spec,seed=42,count=600):
    """Build meridians from a measured part to the observed silhouette.
    Each meridian has independent insertion depth, outer lift and termination.
    Directions near the hidden side of the head do not vote on visible strands.
    """
    rng=np.random.default_rng(seed)
    shell=Shell(scalp)
    front,side=(views[k] for k in ('front','side'))
    fe,fh=profile(masks['front'],front.M)
    se,sh=profile(masks['side'],side.M)
    back=views.get('back')
    if back:
        be,bh=profile(masks['back'],back.M)
    hem=np.mean([fh(-.84),fh(.84)])
    if hem>-.30:
        raise ValueError('This free-hanging solver requires loose hair extending below the eyes')
    # Estimate the front hairline from the highest skin region and the forehead surface.
    angles=np.linspace(0,1.43,180)
    meridian=np.stack([angles*0,-np.sin(angles),np.cos(angles)],-1)
    forehead=meridian*shell.distance(meridian)[:,None]+shell.pivot
    entry=angles[np.argmin(abs(forehead[:,2]-spec['hairline']))]
    spec['entry']=float(entry)
    sign=np.where(np.arange(count)%2,-1,1)
    rank=(np.arange(count)//2+rng.random(count))/np.ceil(count/2)
    layer=rng.uniform(0,1,count)
    # Interior, intermediate and outer guides share the same continuous field.

    pitch=np.clip(-entry+rank*2.05+rng.normal(0,.065,count),-entry-.028,1.23)
    pitch[:2]=-entry
    x=np.interp((pitch+entry)/1.54,np.linspace(0,1,len(spec['seam'])),spec['seam'])
    x+=sign*rng.normal(.005,.014,count)
    rise=normalize(np.stack([x,np.sin(pitch),np.cos(pitch)],-1))
    # Per-row visible inner boundary; prefer the denser region over isolated wisps.
    cx=front.M[0,3]
    col=np.arange(512)
    zfront=front.M[1,2]
    def in_edge(k):
        m=masks['front'] & (k*(col-cx)>0)
        return gaussian_filter1d(np.where(m,abs(col-cx),512).min(1),6)/front.M[0,0]
    edges=np.array([in_edge(-1),in_edge(1)])
    # Profile bounds change rapidly at ears; smooth in height to avoid a shelf.
    samples=np.linspace(0,min(-.32,hem+.16),90)
    left,right=fe(samples)
    near,far=se(samples)
    edge=np.stack([np.interp(front.M[1,3]+samples*zfront,col,a) for a in edges])
    table=gaussian_filter1d(np.stack([-left,right,near,far,*edge]),4,axis=1)
    def shape(z,r,k,l):
        a,c,y0,y1,im,ip=[np.interp(-z,-samples,row) for row in table]
        width=np.where(k>0,c,a)
        inner=np.clip(np.where(k>0,ip,im),.43,.77)
        if back:
            ba,bc=be(np.maximum(z,hem+.25))
            width+=smooth((r-.28)/.34)*.55*(np.where(k>0,-ba,bc)-width)
        # Elliptic rear arc, with a separate face opening taken from the front mask.
        f=np.clip(r/.44,0,1)
        b=np.clip((r-.44)/.56,0,1)
        outer=width*(.82+.178*l)
        inner=np.minimum(inner+.004,outer-.08)
        u=(inner+(outer-inner)*np.sin(f*np.pi*.5))*np.cos(b*np.pi*.5)
        y0=np.minimum(y0,.37)
        mid=.42*y1+.58*y0
        v=y0+(mid-y0)*f+(y1-mid)*np.sin(b*np.pi*.5)
        v=v*(.78+.22*l)
        return np.stack([k*u,v,z],-1)
    equator=shape(np.zeros(count),rank,sign,layer)
    depth=normalize(equator-shell.pivot)
    length=np.arccos(np.clip((rise*depth).sum(1),-1,1))
    fraction=np.clip((1-layer)**1.5*rng.uniform(.48,1,count),0,.88)
    t=np.linspace(0,1,34)[None,:]
    along=fraction[:,None]+(1-fraction[:,None])*t
    angle=along*length[:,None]
    lateral=normalize(depth-rise*(depth*rise).sum(1,keepdims=True))
    ray=np.cos(angle)[...,None]*rise[:,None]+np.sin(angle)[...,None]*lateral[:,None]
    floor=shell.distance(ray)
    target=np.linalg.norm(equator-shell.pivot,axis=1)
    join=target-floor[:,-1]
    height=(spec['cap']-shell.top)*(.55+.76*layer)
    lift=height[:,None]*(1-np.exp(-t*16))
    lift+=smooth((along-.32)/.68)*smooth(t/.21)*(join[:,None]-lift)
    upper=shell.pivot+ray*(floor+lift)[...,None]
    # Keep the first layer slightly lifted, avoiding exposed parallel scalp bands.
    upper=shell.clear(upper,.012*smooth(t/.12))
    upper[:,-1]=equator
    probe=shape(np.full(count,hem+.25),rank,sign,layer)
    sidehem=sh(np.maximum(.42,probe[:,1]))
    end=.65*hem+.35*sidehem
    if back:
        end+=smooth((rank-.27)/.48)*.75*(bh(-probe[:,0])-end)
    end=np.clip(end,hem-.52,hem+.26)
    # Long underlayers support shorter surface locks. Length scatter is continuous.
    end+=layer**1.6*rng.uniform(.08,.63,count)+rng.normal(0,.074,count)-.058
    end=np.minimum(-.15,end)
    u=np.linspace(0,1,31)[None,:]
    z=end[:,None]*u
    r=rank[:,None]+smooth(u)*rng.normal(0,.028,(count,1))
    lower=shape(z,np.clip(r,0,1),sign[:,None],layer[:,None])
    lower[:,:,0]+=sign[:,None]*u**6*rng.normal(.134,.089,(count,1))*(1-rank[:,None]**3)
    lower[:,:,1]+=smooth((u-.63)/.37)*rng.normal(.035,.06,(count,1))
    guides=np.concatenate([upper[:,:-1],lower],1)
    guides=gaussian_filter1d(guides,1.55,axis=1,mode='nearest')
    guides[:,0]=upper[:,0]
    guides=np.array([resample_guide(g,48) for g in guides])
    # Confidence-weighted tangent fit and silhouette pull, gated by visibility.
    base=guides.copy()
    t=np.linspace(0,1,48)[None,:]
    for _ in range(3):
        weight=smooth((.46-rank)/.31)[:,None]
        sideweight=np.sin(rank*np.pi)[:,None]**2
        delta=front.fit(guides)*weight[...,None]+side.fit(guides)*sideweight[...,None]
        if back:
            delta+=back.fit(guides)*smooth((rank-.38)/.46)[:,None,None]
        delta=gaussian_filter1d(delta,1.5,axis=1)
        guides+=np.clip(delta,-.116,.116)*.43*smooth(t/.35)[...,None]
        guides=base+np.clip(guides-base,-.138,.138)
        guides=shell.clear(guides,.023*smooth(t/.15))
    # Infer secondary curl from lower-half orientation dispersion.
    field=(back or side).flow
    sub=field[290:414]
    mag=np.linalg.norm(sub,axis=-1)
    tilt=np.sqrt(np.maximum(0,.5+.5*sub[...,0]/np.maximum(mag,1e-6)))
    texture=np.average(tilt,weights=mag+1.e-8)
    amp=np.clip(texture*.13,.014,.075)
    spec['wave_scale']=float(amp)
    motion=smooth((t-.23)/.71)*(.58+.63*layer[:,None])
    guides=curl_layers(guides,[(1.2,amp,.18),(.69,amp*.54,.092),(.37,amp*.16,.064)],envelope=motion,seed=seed)
    # Vary phase along the cap as well as across depth. Adjacent shafts still
    # share a coherent bend, but the bottom edge no longer crests in unison.
    phase=rank[:,None]*31+layer[:,None]*5+sign[:,None]*1.7
    bend=np.sin(phase+t*(12+4*np.cos(phase*.33)))
    guides[:,:,0]+=amp*motion*(bend*.84+sign[:,None]*smooth((t-.87)/.13))
    guides[:,:,1]+=amp*motion*np.cos(phase+14*t)*.76
    guides=shell.clear(guides,.019*smooth(t/.13))
    guides[:,0]=base[:,0]
    return guides,layer,rank


def populate(guides,layer,rank,*,seed=42,hairs=66000,wet=.24):
    """Expand the solved guide field with the shared strand and weather operators."""
    rng=np.random.default_rng(seed)
    n=len(guides)
    if hairs<n:raise ValueError('Need at least one filament per guide')
    density=(1-.39*layer)*rng.lognormal(0,.45,n)
    density*=1-.35*np.exp(-((rank-.32)/.135)**2)
    counts=1+rng.multinomial(hairs-n,density/density.sum())
    for start in range(0,n,40):
        paths=[];radii=[]
        for i in range(start,min(start+40,n)):
            w=rng.uniform(.036,.098)*(1-.48*layer[i]**2)
            lock=lock_bundle(guides[i],int(counts[i]),w,samples=48,clusters=6,
                             flyaway=.10,tip_spread=.08+.05*layer[i],seed=seed+i,
                             waves=((.59,.012,.043),(.24,.0038,.018)),wave_start=.35,
                             root_radius=.000475*(1.15-.24*layer[i]),tip_ratio=.065,radius_jitter=.26)
            paths.append(lock['paths']);radii.append(lock['radii'])
        hair=rain_groom(np.concatenate(paths),seed=seed+start,wet=wet,radius=.023,wind=(0,0,0))
        yield hair,np.concatenate(radii).astype('f')



def part_growth(scalp,spec,count,seed):
    """Continuous short hairs in the tangent plane of the measured part.
    Sample individual follicles, independently of the long-guide allocation.
    """
    shell=Shell(scalp)
    rng=np.random.default_rng(seed)
    t=np.linspace(0,1,19)[None,:]
    a=rng.uniform(0,1.99,(count,1))
    seam=np.interp(a/1.54,np.linspace(0,1,len(spec['seam'])),spec['seam'])
    sign=rng.choice([-1.,1.],(count,1))
    # Cross over the part behind the crown, leave a narrow irregular opening in front.
    start=.004+.21*rng.random((count,1))**3+rng.normal(0,.009,(count,1))
    start-=smooth((a-1.12)/.55)*rng.uniform(0,.19,(count,1))
    x=seam+sign*(start+t*rng.uniform(.22,.72,(count,1)))
    pitch=a-spec['entry']+rng.normal(0,.021,(count,1))
    # Fine marginal hairs follow the frontal arc, graduating into the temples.
    edge=rng.random((count,1))<.22
    u=rng.uniform(.01,.79,(count,1))
    x=np.where(edge,seam+sign*(u+t*rng.uniform(.09,.36,(count,1))),x)
    pitch=np.where(edge,-spec['entry']-.038-.17*u**2+rng.normal(0,.033,(count,1)),pitch)
    pitch=pitch+t*(rng.normal(.078,.089,(count,1))+.12*smooth((a-.92)/.6))
    d=np.stack([np.sin(x),np.cos(x)*np.sin(pitch),np.cos(x)*np.cos(pitch)],-1)
    h=rng.uniform(.027,.102,(count,1))*np.sin(t*2.62)**.8
    h+=rng.normal(0,.006,(count,1))*np.sin(7*t)
    paths=shell.pivot+d*(shell.distance(d)+h)[...,None]
    radius=rng.uniform(.00032,.00062,(count,1))*(1-.96*t**2)
    radius*=np.where(edge,.65,1.)
    return paths*scalp['unit']+scalp['center'],radius*scalp['unit']

