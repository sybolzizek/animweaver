"""Prepare reusable chart and motion data from a registered body library."""
from pathlib import Path
import sys,os,json,argparse,subprocess
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.wear_evidence import prepare
from operators.wear_surface import build
from operators.paired_optics import recover


def run(recipe,out):
    base=recipe.parent
    rec=json.loads(recipe.read_text(encoding='utf-8-sig'))
    for key in ['surface','rig','core','front','back','body','tone']:
        if key not in rec:raise ValueError('Missing wear input '+key)
    body=(base/rec['body']).resolve(strict=True)
    out.mkdir(parents=True,exist_ok=False)
    (out/'inputs.json').write_text(json.dumps(rec,indent=2))
    (out/'source.txt').write_text(str(recipe),encoding='utf8')
    def blender(mode):
        with (out/(mode+'.log')).open('wb') as log:
            subprocess.run([os.environ.get('ANIMWEAVER_BLENDER') or 'blender','-b',str(body),
                '--disable-autoexec','--python-exit-code','1','-P',str(Path(__file__).with_name('wear_capture.py')),
                '--',str(out),mode],stdout=log,stderr=subprocess.STDOUT,check=True)
    blender('capture')
    prepare(base,rec,out)
    build(base,rec,out)
    if 'optics' in rec:
        np.savez(out/'optics.npz',**recover(base,rec['optics']))
    blender('layer')
    print(out/'Wear.blend')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('recipe',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    run(args.recipe.resolve(strict=True),args.output.resolve())
