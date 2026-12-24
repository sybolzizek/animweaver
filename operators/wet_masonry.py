def wet_masonry(m,images,span=1.8,wet=False):
 t=m.node_tree
 def node(kind):return t.nodes.new('ShaderNode'+kind)
 link=t.links.new
 p=t.nodes.get('Principled BSDF')
 v=node('VectorMath');v.operation='SCALE';v.inputs['Scale'].default_value=1/span
 link(node('NewGeometry').outputs['Position'],v.inputs[0])
 def tex(k):
  a=node('TexImage');a.image=images[k];a.projection='BOX';a.projection_blend=.28;link(v.outputs[0],a.inputs[0]);return a.outputs[0]
 def ramp(src,lo,hi):
  a=node('ValToRGB');link(src,a.inputs[0])
  for e,(x,c) in zip(a.color_ramp.elements,[lo,hi]):e.position=x;e.color=(*c,1)
  return a.outputs[0]
 col=ramp(tex('diff'),(.035,(.012,.017,.022)),(.42,(.24,.263,.27)))
 link(col,p.inputs['Base Color'])
 a,b=(.04,.29) if wet else (.17,.67)
 link(ramp(tex('rough'),(.24,(a,)*3),(.77,(b,)*3)),p.inputs['Roughness'])
 bump=node('Bump');bump.inputs['Distance'].default_value=.005 if wet else .024;bump.inputs['Strength'].default_value=.67
 link(tex('disp'),bump.inputs['Height']);link(bump.outputs[0],p.inputs['Normal'])
 p.inputs['Coat Weight'].default_value=.42 if wet else .14
 p.inputs['Coat Roughness'].default_value=.13

