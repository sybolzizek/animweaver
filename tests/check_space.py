from operators.space import *
from operators.freeform import Cage,sphere
def check():
    p=np.random.default_rng(7).uniform(-1,1,(400,3))
    x,y,z=p.T;truth=np.c_[x+.23*y*z,y+.3*x*x,z-.24*x+.1*y*y]
    cams=[np.array([[1,0,0,0],[0,0,1,0],[0,.08,0,1]]),np.array([[0,1,0,0],[0,0,1,0],[.05,0,0,1]])]
    obs=[dict(camera=m,landmarks=(np.arange(32),project_camera(truth[:32],m)[0]),outline=project_camera(truth,m)[0]) for m in cams]
    errors=[]
    for smooth in [False,True]:
        c=Cage([-1]*3,[1]*3,(3,3,3))
        loss=fit_views(c,p,obs,curvature=smooth)
        assert max(np.diff(loss))<=0
        errors.append(np.linalg.norm((c(p)-truth)[32:],axis=1).mean())
    print('3D error',errors)
    assert errors[1]<errors[0] and errors[1]<.02
    v,f=surface(sphere(np.zeros(3),1),[-2]*3,[2]*3,24)
    assert np.allclose(mesh_field(v,f)([[0,0,0],[2,0,0]]),[-1,1],atol=.03)
    q=flow([[1,0,0]],lambda p:np.c_[-p[:,1],p[:,0],p[:,2]],.02,314)
    assert np.linalg.norm(q[0,-1]-q[0,0])<.005
if __name__=='__main__':check()
