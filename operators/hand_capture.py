"""Recover full arm chains from a cropped MakeHuman fitting and close around a cylinder."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .mh_core import read_core
from .soft_motion import skin

def unit(v):
    return v/np.linalg.norm(v)

def prepare(core,targets,fitted,scale,offset):
    raw,faces,bones,w=read_core(core,targets)
    raw=raw*scale+offset
    rest=fitted.copy()
    result={'faces':np.array(faces),'rest':rest}
    for side in 'RL':
        suffix='.'+side
        def pt(n,i=1):return bones[n+suffix][i]*scale+offset
        def weight(names):return sum(w[n+suffix] for n in names)
        palm=weight(['wrist']+['metacarpal%d'%i for i in range(1,5)])
        fingers=np.array([[w['finger%d-%d%s'%(i,j,suffix)] for j in (1,2,3)] for i in range(1,6)])
        hand=palm+fingers.sum((0,1))
        lower=weight(['lowerarm01','lowerarm02'])
        upper=weight(['upperarm01','upperarm02'])
        shoulder=pt('upperarm01')
        elbow=pt('upperarm02',2)
        wrist=pt('wrist')
        ids=upper>.98
        rot=Rotation.align_vectors(fitted[ids]-shoulder,raw[ids]-shoulder)[0].as_matrix()
        def pose(x):return (x-shoulder)@rot.T+shoulder
        mix=np.clip((lower+hand)*2,0,1)[:,None]
        rest+=mix*(pose(raw)-rest)
        chains=np.array([[pt('finger%d-%d'%(i,j)) for j in (1,2,3)]+[pt('finger%d-3'%i,2)] for i in range(1,6)])
        f=unit(chains[2,0]-wrist)
        n=unit(np.cross(chains[1,0]-chains[4,0],f))
        frame=np.stack([f,n,np.cross(f,n)],1)
        result[side+'basis']=rot@frame
        result[side+'joints']=pose(np.array([shoulder,elbow,wrist]))
        result[side+'chain']=(chains-wrist)@frame
        result[side+'finger']=fingers
        result[side+'weight']=np.stack([upper,lower,hand],1)
    return result

def quad_samples(faces,count):
    """Single Catmull-Clark step as sparse stencils for interior hand vertices."""
    from scipy.sparse import csr_matrix,eye,vstack,diags
    faces=np.asarray(faces)
    if faces.shape[1]!=4:raise ValueError('Expected quadrilateral anatomy cage')
    def incidence(rows,n):
        return csr_matrix((np.ones(rows.size), (np.repeat(np.arange(len(rows)),rows.shape[1]),
                           rows.ravel())),shape=(len(rows),n))
    edges,index=np.unique(np.sort(np.stack([faces,np.roll(faces,-1,1)],2).reshape(-1,2),1),
                          axis=0,return_inverse=True)
    f=incidence(faces,count)
    e=incidence(edges,count)
    ef=incidence(index.reshape(-1,4),len(edges)).T
    n=np.maximum(1,np.asarray(e.sum(axis=0)).ravel())
    corner=diags(1/n**2)@(f.T@f*.25+e.T@e)+diags(1-3/n)
    return vstack((corner,(e+ef@f*.25)*.25,f*.25),format='csr')


def curl(data,side,*,cylinder=None,flex=.4,subdivided=False):
    """Damped flexion with soft contact on weighted finger surface samples."""
    rest=data['rest']
    wrist=data[side+'joints'][2]
    axes=data[side+'basis']
    sign=1 if side=='R' else -1
    local=(rest-wrist)@axes
    p=local.copy()
    stencils=quad_samples(data['faces'],len(rest)) if cylinder is not None and subdivided else None
    for i,(chain,weights) in enumerate(zip(data[side+'chain'],data[side+'finger'])):
        mask=weights.sum(0)>.001
        values=weights[:,mask].T
        blend=np.column_stack([np.maximum(0,1-values.sum(1)),values])
        def deform(t):
            frames=[np.eye(4)]
            for j,angle in enumerate(t[:3]):
                basis=np.eye(4)
                r=Rotation.from_rotvec([0,0,angle]).as_matrix()
                if j==0:
                    r=Rotation.from_rotvec([0,t[3],0]).as_matrix()@r
                basis[:3,:3]=r
                basis[:3,3]=chain[j]-r@chain[j]
                frames.append(frames[-1]@basis)
            return skin(local[mask],np.array(frames),blend)
        init=np.array([.64,1.18,.65,0])*flex
        if i==0:init=np.array([.48,.24,.18,-.24*sign])*flex
        if cylinder is not None:
            if i==0:init=np.array([-.12,.1,.08,.32])
            center,radius,height=cylinder
            if stencils is not None:
                rows=stencils[stencils@weights.sum(0)>.35]
                base=rows@local
                moved=rows[:,mask]
            def residual(t):
                pts=deform(t)
                if stencils is not None:pts=base+moved@(pts-local[mask])
                q=pts-center
                d=np.maximum(np.linalg.norm(q[:,:2],axis=1)-radius,np.abs(q[:,2])-height/2)
                return np.r_[.024*(t-init),np.minimum(d-.004,0)*4,
                             min(d) if i<4 else 0]
            sol=least_squares(residual,init,bounds=([-.85,0,0,-.9],[1.6,1.8,1.55,.9]),max_nfev=45)
            init=sol.x
            print(side,i,sol.fun[-1],min(sol.fun[4:-1])/4)
        p[mask]+=deform(init)-local[mask]
    rest[:]+=(p-local)@axes.T

def revolved_profile(crop):
    """Read the visible top of an upright pocket prop over a black background."""
    rgb=np.asarray(crop.convert('RGB'))
    mask=rgb.max(2)>21
    h,w=mask.shape
    ids=np.arange(w)
    col=mask[:h//2].sum(0)
    core=ids[col>col.max()*.67]
    center=np.median(core)
    band=mask & (abs(ids-center)<len(core)*.64)
    rows=np.flatnonzero(band.sum(1)>len(core)*.42)
    top=rows[0]
    tone=np.median(rgb[top:h//2,core],axis=1).astype(float)
    start=np.where((tone[:,0]>tone[:,1]*1.8)&(tone[:,0]>110))[0]
    split=top+start[0] if len(start) else h//3
    return np.array([len(core)*.5/(h-top),(split-top)/(h-top)]),np.median(tone[split-top:],axis=0)/255

