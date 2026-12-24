"""Offline review of image support. Relative fields only, never treated as metric geometry."""
from pathlib import Path
import sys,json,argparse
import numpy as np
from PIL import Image,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.portrait_run.surface_pass import session,model_paths
from operators.surface_edit.relief import moge_geometry


def readout(images,folder):
    paths=[p.resolve(strict=True) for p in images]
    folder.mkdir(parents=True,exist_ok=False)
    model=session(model_paths()[0])
    report=[]
    rows=[]
    for i,path in enumerate(paths):
        with Image.open(path) as src:
            im=ImageOps.exif_transpose(src).convert('RGB')
        size=im.size
        im.thumbnail((960,960))
        data=moge_geometry(model,np.asarray(im),mirror=True)
        confidence=data['confidence']
        if not all(np.isfinite(arr).all() for arr in data.values()):raise ValueError('Invalid fields for '+str(path))
        name=f'view{i:02d}'
        np.savez_compressed(folder/(name+'.npz'),**data)
        z=data['depth']
        valid=confidence>.5
        low,high=np.percentile(z[valid] if valid.any() else z,[3,97])
        depth=np.clip((high-z)/max(1.e-7,high-low),0,1)
        colors=np.clip((data['normals']+1)*.5,0,1)
        row=Image.new('RGB',(960,196),(26,26,26))
        for j,panel in enumerate([im.copy(),Image.fromarray((depth*255).astype('uint8')),
                                  Image.fromarray((colors*255).astype('uint8')),
                                  Image.fromarray((confidence*255).astype('uint8'))]):
            panel.thumbnail((238,192))
            row.paste(panel,(j*240+(240-panel.width)//2,(196-panel.height)//2))
        rows.append(row)
        report.append(dict(name=name,path=str(path),source_size=size,field_size=im.size,valid_fraction=float(valid.mean())))
    sheet=Image.new('RGB',(960,len(rows)*196))
    for j,row in enumerate(rows):sheet.paste(row,(0,j*196))
    sheet.save(folder/'Evidence.jpg',quality=94)
    (folder/'sources.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('images',type=Path,nargs='+')
    args=ap.parse_args()
    readout(args.images,args.output)
