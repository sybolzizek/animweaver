"""Create an offline comparison with relative paths. No embedded renders."""

import argparse
from pathlib import Path
import json
import os

PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>人像对比</title><style>
*{box-sizing:border-box}body{margin:0;background:#101113;color:#e6e6e7;font:14px system-ui}
header,footer,nav{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:8px}
header{padding:14px 0}nav{margin:0 9px}button{border:1px solid #383838;color:inherit;background:#202224;cursor:pointer;border-radius:6px;font:inherit;padding:5px 12px}button[aria-pressed=true]{color:#121314;background:#ece5dc}
main{margin:auto;position:relative;width:min(96vw, calc((100svh - 132px)*5/6),1200px);aspect-ratio:5/6;background:#252727;touch-action:none;cursor:ew-resize}
img{width:100%;height:100%;object-fit:contain;position:absolute;inset:0;pointer-events:none}
main:after{content:'↔';position:absolute;left:var(--x);top:50%;transform:translate(-50%,-50%);background:#141417ab;border-radius:50%;border:1px solid white;padding:7px}
#divider{position:absolute;left:var(--x);height:100%;border-left:1px solid #ffffffbc}
#left{clip-path:inset(0 calc(100% - var(--x)) 0 0)}
footer{margin-top:12px}input{accent-color:#ddd5cc;width:min(50vw,440px)}a{color:#e1c9a9;text-decoration:none}body.large main{width:min(98vw,1200px)}
@media(max-width:700px){button{font-size:13px;padding:4px 7px}}
</style><header><nav id="subjects"></nav><nav id="angles"></nav><nav id="layers"></nav><button id="zoom">放大</button><a id="sheet" target="_blank">参考三视图</a></header>
<main style="--x:50%"><img id="right" alt="本轮"><img id="left" alt="对照"><div id="divider"></div></main>
<footer><span id="label">上版</span><input type=range aria-label="分界线" min=0 max=1000 value=500><span>本轮</span></footer>
<script>
const data=__DATA__, get=id=>document.getElementById(id), canvas=document.querySelector("main"),slider=document.querySelector('input');
let id=0,angle=0,layer=0;
function menu(name,items,active,change){
 const bar=get(name);bar.replaceChildren();items.forEach((text,i)=>{let b=document.createElement('button');b.textContent=text;b.setAttribute('aria-pressed',active===i);b.onclick=()=>{change(i);show();bar.children[i].focus()};bar.appendChild(b)})}
function show(){
 const supported=a=>a===0||(a===1&&data[id].oblique);
 menu("subjects",data.map(item=>item.name),id,i=>{id=i;if(!supported(angle))layer=0});
 menu("angles",["正面","斜面","侧面"],angle,i=>{angle=i;if(!supported(i))layer=0});
 menu("layers",["上版","灰模","皮肤"],layer,i=>{layer=i;if(i&&!supported(angle))angle=0});
 let d=data[id],file=['Front','Oblique','Profile'][angle]+'.png';
 get('right').src=d.new+'/'+file;get('left').src=layer?d.new+'/'+['','Clay','Skin'][layer]+(angle?'Oblique':'')+'.png':d.old+'/'+file;
 get('label').textContent=['上版','灰模','皮肤'][layer];get('sheet').href=d.sheet}
function drag(e){let box=canvas.getBoundingClientRect();slider.value=1000*(e.clientX-box.left)/box.width;slider.oninput()}
slider.oninput=()=>canvas.style.setProperty('--x',slider.value/10+'%');
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag(e)};
canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))drag(e)};
get('zoom').onclick=e=>{e.target.textContent=document.body.classList.toggle('large')?'适应窗口':'放大'};show()
</script></html>"""


def write(path, groups):
    def relative(p):
        return Path(os.path.relpath(p, path.parent)).as_posix()

    data = []
    for label, old, new in groups:
        old, new = Path(old), Path(new)
        configs = [
            json.loads((p / "input.json").read_text(encoding="utf8"))
            for p in [old, new]
        ]
        a, b = [Path(o["sheet"]).resolve() for o in configs]
        if a != b:
            raise ValueError("Different subjects")
        for folder, names in [
            (old, ["Front", "Oblique", "Profile"]),
            (new, ["Front", "Oblique", "Profile", "Skin", "Clay"]),
        ]:
            for name in names:
                if not (folder / (name + ".png")).is_file():
                    raise FileNotFoundError(name)
        data.append(
            dict(
                name=label,
                old=relative(old),
                new=relative(new),
                sheet=relative(a),
                oblique=all(
                    (new / (name + "Oblique.png")).is_file()
                    for name in ("Clay", "Skin")
                ),
            )
        )
    with path.open("x", encoding="utf8") as fp:
        fp.write(PAGE.replace("__DATA__", json.dumps(data).replace("<", r"\u003c")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--pair", nargs=3, action="append", required=True)
    args = parser.parse_args()
    write(args.out, args.pair)
