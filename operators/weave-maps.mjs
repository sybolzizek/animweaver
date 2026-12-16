/** Rasterize editable, self-contained textile masks to packed RGB (row zero = V zero). */
import sharp from 'sharp'
export async function weaveMaps(layers,width,height) {
  if(!Number.isInteger(width)||!Number.isInteger(height)||Math.min(width,height)<1||width*height>16777216)
    throw RangeError('invalid output size')
  if(layers.length!==3)throw RangeError('expected three masks')
  const planes=await Promise.all(layers.map(async svg=>{
    if(!svg)return Buffer.alloc(width*height)
    const input=Buffer.from(svg)
    const meta=await sharp(input).metadata()
    if(meta.format!=='svg')throw TypeError('expected SVG input')
    return sharp(input,{density:Math.min(2400,Math.ceil(144*Math.max(width/meta.width,height/meta.height)))})
      .resize(width,height,{fit:'fill'}).flatten({background:'#000'}).greyscale().flip().raw().toBuffer()
  }))
  const rgb=Buffer.alloc(width*height*3)
  for(let i=0;i<width*height;i++)for(let c=0;c<3;c++)rgb[3*i+c]=planes[c][i]
  return rgb
}
