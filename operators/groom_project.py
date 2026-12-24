"""Reference groom, run inside the AnimWeaver Python runtime."""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.groom_fit import observe,solve,populate,part_growth
from operators.portrait_run.surface_pass import session,model_paths


def sources(folder):
    files={}
    for p in folder.iterdir():
        if p.suffix.lower() not in ('.jpg','.png','.jpeg','.webp'):continue
        for k in ('front','side','profile','back','top'):
            if p.stem.lower() in (k,'hair_'+k+'_crop'):
                key='side' if k=='profile' else k
                if key in files:raise ValueError('Ambiguous '+key+' reference')
                files[key]=p
    if not {'front','side'}<=files.keys():raise ValueError('Provide front and side images')
    return files


def main():
    ap=argparse.ArgumentParser()
    for k in ('head','views','out'):ap.add_argument(k,type=Path)
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument('--motion',action='store_true')
    modes.add_argument('--asset-only',action='store_true',help='Save editable groom without studio renders')
    ap.add_argument('--guides',type=int,default=600)
    ap.add_argument('--hairs',type=int,default=66000)
    ap.add_argument('--wet',type=float,default=.24)
    ap.add_argument('--seed',type=int,default=42)
    a=ap.parse_args()
    if not a.head.is_file() or not (a.hairs>=a.guides>=16 and 0<=a.wet<=1 and a.seed>=0):
        ap.error('Check head, hairs >= guides >= 16, wet in [0,1], seed >= 0')
    files=sources(a.views.resolve())
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    def blender(stage):
        with (out/(stage+'.log')).open('wb') as log:
            subprocess.run([os.environ.get('ANIMWEAVER_BLENDER') or 'blender','-b',str(a.head.resolve()),
                '--disable-autoexec','--python-exit-code','1','-P',str(Path(__file__).with_name('groom_blender.py')),
                '--',stage,str(out)],stdout=log,stderr=subprocess.STDOUT,check=True)
    blender('sample')
    s=np.load(out/'scalp.npz')
    m,v,c=observe(files,s,out,session(model_paths()[1]))
    g,l,r=solve(s,m,v,c,count=a.guides,seed=a.seed)
    c['short_hairs']=int(a.hairs*.36)
    roots,radii=part_growth(s,c,c['short_hairs'],a.seed)
    np.savez(out/'growth.npz',paths=roots.astype('f'),radii=radii.astype('f'))
    c.update(hairs=a.hairs,guides=a.guides,wet=a.wet,seed=a.seed,motion=a.motion,asset_only=a.asset_only,
             source=str(a.head.resolve()),references={k:str(p) for k,p in files.items()})
    (out/'fit.json').write_text(json.dumps(c,indent=2),encoding='utf8')
    np.savez(out/'guides.npz',paths=g*s['unit']+s['center'],layer=l,rank=r)
    tmp=out/'fibers.npy'
    buf=np.lib.format.open_memmap(tmp,mode='w+',dtype='f',shape=(a.hairs,g.shape[1],4))
    i=0
    for hair,radius in populate(g,l,r,seed=a.seed,hairs=a.hairs,wet=a.wet):
        j=i+len(hair)
        buf[i:j,:,:3]=hair*s['unit']+s['center']
        buf[i:j,:,3]=radius*s['unit']
        i=j
    del buf
    blender('install')
    tmp.unlink()
    if a.motion:
        subprocess.run(['ffmpeg','-loglevel','error','-framerate','24','-i',str(out/'frames/%04d.png'),
            '-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'Orbit.mp4')],check=True)
    print(out)


if __name__=='__main__':main()
