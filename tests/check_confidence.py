import numpy as np
from operators.surface_edit.confidence import confidence
a=np.zeros((4,2))
b=np.array([[0,0],[3,4],[np.nan,0],[0,0]])
kw=dict(tolerance=5,visibility=[1,1,1,0],shadow=[1,0,0,0])
assert np.allclose(confidence(a,b,**kw),[1,2**-.5,1,0])
assert confidence(a,b,photometric=True,**kw)[0]==0
from operators.surface_edit.confidence import ensemble_confidence
missing=np.full_like(a,np.nan)
assert np.allclose(ensemble_confidence(a,[missing,b,b,a],**kw),confidence(a,b,**kw))
assert np.allclose(ensemble_confidence(a,[missing],**kw),confidence(a,a,**kw))
