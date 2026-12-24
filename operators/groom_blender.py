"""Blender adapter for the AnimWeaver Portrait coordinate convention."""
from pathlib import Path
import sys
import bpy as b
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.portrait_run.portrait_groom import installed_surface

BASE = ('Part', 'Crown', 'Sweep', 'Nape', 'Temple')


def sample(scene, folder):
    surface = installed_surface(scene.objects['Portrait'])
    rig = scene.objects['Portrait rig']
    eyes = np.array([rig.data.bones['Eye.'+side].head_local[:] for side in 'LR'])
    unit = np.linalg.norm(eyes[0]-eyes[1]) / .6
    if not .0001 < unit < 1.e4:
        raise ValueError('Invalid eye spacing')
    top = surface.p[:, 2].max()
    upper = surface.p[surface.p[:, 2] > eyes[:, 2].mean()]
    center = np.array([eyes[:, 0].mean(), np.percentile(upper[:, 1], [1, 99]).mean(),
                       eyes[:, 2].mean()])
    origin = center + np.array([0,0,.19])*unit
    # Radial BVH intersections give a smooth scalp obstacle even without a base groom.
    phi, az = np.meshgrid(np.linspace(0,2.14,140),np.linspace(-np.pi,np.pi,242),indexing='ij')
    rays = np.stack((np.sin(az)*np.sin(phi), -np.cos(az)*np.sin(phi), np.cos(phi)),2)
    radius = []
    for ray in rays.reshape(-1,3):
        hit = surface.tree.ray_cast(origin+2*unit*ray, -ray, 2*unit)[0]
        radius.append(np.linalg.norm(np.asarray(hit)-origin)/unit if hit is not None else np.nan)
    nose = surface.p[(np.abs(surface.p[:,0]-center[0])<.17*unit)&
                     (np.abs(surface.p[:,2]-center[2]+.36*unit)<.24*unit),1].min()
    np.savez(folder/'scalp.npz',center=center,unit=unit,radius=np.array(radius).reshape(phi.shape),
             top=(top-center[2])/unit,nose=(nose-center[1])/unit,eyes=(eyes-center)/unit)


if __name__=='__main__':
    stage, path = sys.argv[sys.argv.index('--')+1:][:2]
    d = Path(path)
    if stage=='sample':
        sample(b.context.scene,d)
    else:
        from operators.groom_install import install
        install(b.context.scene,d)


