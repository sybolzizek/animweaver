import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.freeform import Cage,sphere
from operators.space import *
def camera(angle):
    a=np.deg2rad(angle)
    return np.array([[np.cos(a),np.sin(a),0,0],[0,0,1,0],[0,0,0,1.]])
def main(out):
    out.mkdir()
    def body(p):
        x,y,z=np.moveaxis(p,-1,0)
        return (np.sqrt((x/1.03)**2+(y/.66)**2+(z/1.12)**2)-1)*.75
    def bore(p):
        return np.hypot(p[...,0],p[...,2]-.11)-.46
    field=combine(combine(body,sphere(np.array([.45,0,.68]),.47),smooth=.2),bore,'cut',.16)
    v,f=surface(field,[-1.5]*3,[1.5]*3,58)
    a,b,c=v[f].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    def target(p):
        x,y,z=p.T
        return np.c_[x*(1-.28*z)+.34*z+.18*z*z,y*(1+.29*x)+.27*z*z,z*1.17-.22*x+.16*y]
    truth=target(v)
    anchors=np.random.default_rng(43).choice(len(v),32,replace=False)
    hold=camera(53)
    def score(q):
        return float(np.linalg.norm(project_camera(q,hold)[0]-project_camera(truth,hold)[0],axis=1).mean())
    data={}
    results=dict(initial=v,target=truth,faces=f)
    for mode in ['outline','combined']:
        cage=Cage([-1.4]*3,[1.4]*3,(3,3,3))
        views=[]
        for angle in (0,90):
            m=camera(angle);u=project_camera(truth,m)[0]
            obs=dict(camera=m,outline=u)
            if mode=='combined':obs['landmarks']=(anchors,u[anchors])
            views.append(obs)
        loss=fit_views(cage,v,views)
        q=cage(v);results[mode]=q
        aa,bb,cc=q[f].transpose(1,0,2)
        data[mode]=dict(unseen_mean=score(q),train_loss=[loss[0],loss[-1]],normal_reversals=int(((n*np.cross(bb-aa,cc-aa)).sum(1)<0).sum()))
    data['baseline']=score(v)
    print(data,flush=True)
    np.savez(out/'geometry.npz',**results)
    (out/'scores.json').write_text(json.dumps(data,indent=2))
    assert data['combined']['unseen_mean']<.1*data['baseline']
    assert data['combined']['normal_reversals']==0
if __name__=='__main__':main(Path(sys.argv[1]))
