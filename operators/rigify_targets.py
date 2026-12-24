"""Bake world-space contact targets on a fitted Rigify FK chain."""
import numpy as np
from mathutils import Vector
from .rigify_fit import world_fk
from .stance import hinge

def aim(a,b):
    return np.asarray(Vector(a).rotation_difference(Vector(b)).to_matrix())

def bake_targets(rig,frame,previous,root,rotation,chest,head,shoulders,goals):
    """root is the desired midpoint of thigh heads; all positions in rig space.
    goals[(side, 'leg'|'arm')] = (end point, bend point, end rotation).
    Rotations are absolute deltas from rest, not local parent rotations.
    """
    pb=rig.pose.bones
    def apply(rotations,translations=None):
        world_fk(rig,rotations,frame,previous,translations)
    def hips():
        return np.mean([pb['thigh_fk.'+s].head[:] for s in 'LR'],axis=0)
    h=np.array(pb['torso'].bone.head_local)
    rest=np.mean([pb['thigh_fk.'+s].bone.head_local[:] for s in 'LR'],axis=0)
    shift=root+rotation@(h-rest)-h
    apply({'torso':rotation},{'torso':shift})
    apply({'chest':chest})
    correction=root-hips()
    if np.linalg.norm(correction)>1e-5:apply({'torso':rotation},{'torso':shift+correction})
    apply({'head':head,**{'shoulder.'+s:m for s,m in shoulders.items()}})
    layers=[{} for _ in range(4)]
    for (s,kind),(end,bend,Q) in goals.items():
        leg=kind=='leg'
        keys=('thigh','shin','foot') if leg else ('upper_arm','forearm','hand')
        names=[n+'_fk.'+s for n in keys]
        pts=np.array([pb[n].bone.head_local[:] for n in names])
        start=np.array(pb[names[0]].head)
        R=rotation if leg else chest
        pole=np.asarray(bend)-start
        mid,tip,*_=hinge(pts,start,end,pole,rest_pole=[0,-1,.1] if leg else [1 if s=='L' else -1,.6,0])
        for j,v in enumerate([mid-start,tip-mid]):
            layers[j][names[j]]=aim(R@(pts[j+1]-pts[j]),v)@R
        layers[2][names[2]]=Q
        if leg:layers[3]['toe_fk.'+s]=Q
    for layer in layers:
        if layer:apply(layer)
    return {(s,k):np.linalg.norm(np.asarray(pb['DEF-'+('foot' if k=='leg' else 'hand')+'.'+s].head)-v[0]) for (s,k),v in goals.items()}
