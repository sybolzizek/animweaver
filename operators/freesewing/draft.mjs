// Optional Node bridge. Keep drafting and all design math in FreeSewing.
import { Simon } from '@freesewing/simon'
import { readFileSync } from 'node:fs'

const {measurements, options={}, svg=false} = JSON.parse(readFileSync(0, 'utf8'))
const supported = ['chestEase','waistEase','hipsEase','lengthBonus','sleeveLengthBonus','shoulderEase','cuffEase','collarEase','cuffLength']
for (const [k,v] of Object.entries(options))
  if (!supported.includes(k) || !Number.isFinite(v)) throw Error('Unsupported Simon option: '+k)
const design = new Simon({ measurements, sa:0, options: {
  ...options, backDarts:'never', hemStyle:'straight', boxPleat:false
}})
for (const k of ['biceps','chest','hpsToBust','hpsToWaistBack','neck','shoulderToShoulder','shoulderSlope','waistToArmpit','waistToHips','waist','hips','shoulderToWrist','wrist'])
  if (!(Number.isFinite(measurements[k]) && measurements[k] > 0)) throw Error('Missing measurement: '+k)
design.draft()
const part = name => design.parts[0]['simon.'+name]
const xy = p => [p.x,p.y]
// Transfer primitives, never annotations, layout transforms or seam allowances.
function edge(path, start, end) {
  const ops = path.ops
  const find = p => ops.findIndex(o => Math.hypot(o.to.x-p.x,o.to.y-p.y)<1e-5)
  const i = start ? find(start) : 0, j = end ? find(end) : ops.length-1
  if (i<0 || j<=i) throw Error('Unexpected Simon seam topology')
  const points = [xy(ops[i].to)]
  for(const op of ops.slice(i+1,j+1)){
    if(op.type==='line') points.push(xy(op.to))
    else if(op.type==='curve'){
      const a=points.at(-1), b=xy(op.cp1), c=xy(op.cp2), d=xy(op.to)
      for(let k=1;k<=64;k++){
        const t=k/64,u=1-t
        points.push(a.map((v,h)=>u**3*v+3*u*u*t*b[h]+3*u*t*t*c[h]+t**3*d[h]))
      }
    } else throw Error('Unexpected seam operation '+op.type)
  }
  return points
}
const out = {measurements,options,unit:'mm',version:'4.10.2'}
for(const key of ['front','back']){
  const {points:p,paths:h}=part(key)
  const arm = key==='front' ? edge(h.saBaseFromArmhole,p.armhole,p.shoulder)
    : [...edge(h.saBase,p.armhole,p.armholeYokeSplit), ...edge(h.backArmholeYoke).slice(1)]
  out[key]={neck:edge(h[key+'Collar']).reverse(), arm:arm.reverse(),
    side:edge(h.saBase,p.hem,p.armhole).reverse(),hem:edge(h.hemBase)}
}
const {paths}=part('sleeve')
out.sleeve={cap:edge(paths.sleevecap),wrist:edge(paths.cuffBase).reverse(),
  band:measurements.shoulderToWrist*(options.cuffLength??0.10)}
if(svg) out.svg=design.render()
process.stdout.write(JSON.stringify(out))

