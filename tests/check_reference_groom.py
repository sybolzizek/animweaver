"""Headless regression on an analytic scalp, without a portrait checkpoint."""
from pathlib import Path
import tempfile
import numpy as np
from operators.groom_project import sources
from operators.groom_fit import HairView, solve, populate, part_growth


def check():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        for fn in ['front.png','Hair_Side_crop.png','other.png']:(p/fn).touch()
        assert sorted(sources(p))==['front','side']
        (p/'profile.jpg').touch()
        try:sources(p)
        except ValueError:pass
        else:raise AssertionError('Ambiguous reference accepted')
    s=dict(radius=np.full((140,242),.79),top=.98,unit=1.,center=np.zeros(3))
    spec=dict(cap=1.12,hairline=.72,part=.02,seam=[.02]*24)
    v,u=np.indices((512,512))
    masks=dict(front=(abs(u-256)<153)&((abs(u-256)>92)|(v<103)),
               side=(u>188)&(u<432))
    views={}
    for k,m in masks.items():
        m&=(v>=56)&(v<=411)
        image=np.repeat((m*105).astype(np.uint8)[:,:,None],3,axis=2)
        views[k]=HairView(image,m,[[135*(k=='front'),135*(k=='side'),0,256],[0,0,-135,210]])
    g,l,r=solve(s,masks,views,spec,count=81)
    assert g.shape==(81,48,3) and np.isfinite(g).all()
    # Front roots must lie toward the nose, rear roots behind the ears.
    assert np.median(g[r<.1,0,1])<-.36
    assert np.median(g[r>.9,0,1])>.36
    assert np.allclose(np.linalg.norm(g[:,0]-[0,0,.19],axis=-1),.79,atol=.003)
    p,rad=part_growth(s,spec,105,20)
    assert np.allclose(np.linalg.norm(p[:,0]-[0,0,.19],axis=-1),.79)
    assert np.all(rad[:,0]>rad[:,-1])
    n=0
    for hair,radii in populate(g,l,r,hairs=1025):
        assert hair.shape[:2]==radii.shape and np.isfinite(hair).all()
        assert np.all(radii[:,0]>radii[:,-1])
        n+=len(hair)
    assert n==1025


if __name__=='__main__':
    check()
    print('Reference groom checks passed')
