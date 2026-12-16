import {weaveMaps} from '../operators/weave-maps.mjs'
import {writeFile,mkdir} from 'node:fs/promises'
import {join} from 'node:path'
const out=process.argv[2]
await mkdir(out)
const cloud='<path d="M1 76 Q23 73 25 53 C27 38 45 40 44 52 C43 61 32 58 35 52 M13 89 C33 89 61 64 57 42 C53 21 29 30 34 17 C38 5 53 13 46 18 M30 96 Q77 70 68 29 Q86 43 79 60 Q97 47 89 21 M57 80 C90 81 90 62 80 66 C74 69 80 75 82 71 M54 8 Q58 23 72 23 Q62 16 64 5" />'
const leaf='<path fill="white" stroke="none" d="M28 83Q56 60 51 39Q68 60 28 83 M12 74Q3 53 21 36Q15 58 12 74 M66 91Q80 80 95 80Q89 96 66 91"/>'
function wrap(w,h,body){return '<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'"><g stroke="white" fill="none" stroke-linecap="round">'+body+'</g></svg>'}
function tile(w,h,dx,dy,body){return '<defs><pattern id="repeat" width="'+dx+'" height="'+dy+'" patternUnits="userSpaceOnUse">'+body+'</pattern></defs><rect width="'+w+'" height="'+h+'" fill="url(#repeat)" stroke="none"/>'}
for(const [name,w,h,sw,sh] of [['Ground',600,900,1024,1536],['Lapel',100,1400,256,2048],['Cuff',100,500,384,1536],['Mantle',100,1800,256,3072]]){
 const ground=name==='Ground',mantle=name==='Mantle'
 const base=tile(w,h,100,100,'<g stroke-width="2.5" opacity="'+(ground?'.48':'.38')+'">'+cloud+leaf+'</g>')
 const trim=ground?'':tile(w,h,100,200,'<g stroke-width="2.3" transform="translate(11 0) scale(.78 1)">'+cloud+leaf+'</g><g stroke-width="1.9" transform="translate(89 100) scale(-.78 1)">'+cloud+leaf+'</g>')+'<path stroke-width="2" d="M3 0V'+h+' M97 0V'+h+'"/><path d="M8 0V'+h+' M92 0V'+h+'"/>'
 const gold=mantle?'<g opacity=".32">'+trim+'</g><path stroke-width="2" d="M4 0V1800 M96 0V1800 M0 36H100 M0 41H100 M0 1760H100 M0 1765H100"/>':trim
 const fiber=tile(w,h,4,4,'<path opacity=".58" stroke-width=".8" d="M0 0L4 4 M-2 2L2 6 M2 -2L6 2"/>')
 const layers=[base,gold,fiber].map(x=>wrap(w,h,x))
 for(let i=0;i<3;i++)await writeFile(join(out,name+i+'.svg'),layers[i])
 await writeFile(join(out,name+'.rgb'),await weaveMaps(layers,sw,sh))
}
