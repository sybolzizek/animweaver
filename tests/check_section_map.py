import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.section_map import section_values, relax_paths, region_weights
from types import SimpleNamespace as Obj

samples=np.linspace(-1,3,401)
table=[[0,0,1],[.6,.8,.82],[2,2,1]]
values=section_values(samples,table)
assert np.all(np.diff(values[:,0])>=-1e-12)
assert values[:,1].min()>=.82-1.e-8 and values[:,1].max()<=1
assert np.allclose(section_values(np.array(table)[:,0],table),np.array(table)[:,1:])
x=np.random.default_rng(14).normal(size=(3,15,3))
q=relax_paths(x,.44,passes=8)
assert np.array_equal(q[:,[0,-1]],x[:,[0,-1]])
assert np.array_equal(relax_paths(x,0),x)
assert np.linalg.norm(np.diff(q,axis=1))<np.linalg.norm(np.diff(x,axis=1))
groups=[Obj(name="hand.R",index=0),Obj(name="thigh.R",index=1)]
verts=[Obj(groups=[Obj(group=i,weight=.98)]) for i in range(2)]
mask=region_weights(Obj(vertex_groups=groups),Obj(data=Obj(vertices=verts)),('hand',))
assert np.array_equal(mask,[1,0])
print("Station, strand and region checks OK")
