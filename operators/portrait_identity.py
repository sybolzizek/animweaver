"""Independent multiview inspection for a calibrated portrait, preserving the source."""
from pathlib import Path
import sys,os,subprocess,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',type=Path)
    ap.add_argument('sheet',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--head',type=Path)
    ap.add_argument('--body',type=Path)
    ap.add_argument('--mesh')
    ap.add_argument('--dense',action='store_true',help='Use multiview MoGe-2 depth and normal evidence')
    a=ap.parse_args()
    if bool(a.body)!=bool(a.mesh):ap.error('Supply --body and --mesh together')
    src=a.archive.resolve(strict=True)
    sheet=a.sheet.resolve(strict=True)
    head=(a.head or src/'Portrait.blend').resolve(strict=True)
    torso=str(a.body.resolve(strict=True)) if a.body else '-'
    lab=Path(os.environ.get('ANIMWEAVER_LAB') or json.loads((src/'input.json').read_text())['lab'])
    sys.path[:0]=[str(lab),str(lab.parent/'.freeform-deps')]
    from operators.portrait_run.identity_fit import observations
    import numpy as np
    d=a.output.resolve()
    d.mkdir(parents=True,exist_ok=False)
    result=observations(src,sheet,dense=a.dense)
    np.savez(d/'observations.npz',**result)
    (d/'inputs.json').write_text(json.dumps(dict(archive=str(src),sheet=str(sheet),head=str(head),body=torso,mesh=a.mesh,dense=a.dense),indent=2))
    script=Path(__file__).parent/'portrait_run/identity_study.py'
    with (d/'render.log').open('wb') as log:
        subprocess.run([os.environ.get('ANIMWEAVER_BLENDER') or 'blender','-b',str(head),
                        '--disable-autoexec','--python-exit-code','1','-P',str(script),'--',str(d),
                        str(src),torso,a.mesh or '-'],stdout=log,stderr=subprocess.STDOUT,check=True)
    print(d/'Study.blend')


if __name__=='__main__':main()
