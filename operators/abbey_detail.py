import math, random
from math import pi,sin,cos
def dress(b,col,mesh,block,turn,pipe):
    rng=random.Random(41)
    R=rng.uniform
    rock=[b.data.materials['Basalt '+str(i)] for i in range(3)]
    metal=b.data.materials['Forged']
    bronze=b.data.materials['Gilt bronze']
    for ob in list(col.objects):
        if ob.name.startswith('Creeper') and rng.random()<.65:ob.hide_render=True
        if ob.type=='LIGHT':ob.data.energy*=1.32
    for m in rock:
        for n in m.node_tree.nodes:
            if n.type=='BUMP':n.inputs['Distance'].default_value=.046
    def shaft(x,y,z,h,r):
        turn(x,y,z,[(t*h,k*r) for t,k in [(0,1.42),(.04,1.42),(.07,1.12),(.09,1.25),(.11,1),(.79,1),(.81,1.19),(.83,1.19),(.84,1),(.96,1.6),(1,1.62)]],rock[1],24)
        for j in range(10):
            a=j*pi/5
            pipe([(x+r*k*cos(a),y+r*k*sin(a),z+h*t) for k,t in [(1,.83),(1.17,.89),(1.59,.934),(1.64,.95),(1.5,.96)]],r*.21,rock[2])
    def pointed(x,y,z,w,r):
        for d in (-1,1):
            pipe([(x+d*w*(2*cos(i*pi/60)-1),y,z+2*w*sin(i*pi/60)) for i in range(21)],r,rock[2])
    for x in [-4.35,-1.45,1.45,4.35,7.25]:
        for off in [-.48,0,.48]:shaft(x+off,3.925,.92,.61,.036)
        for off in [-.24,.24]:pointed(x+off,3.92,1.53,.24,.029)
        for r in [.51,.58]:
            pointed(x,3.94,1.31,r,.038)
            for d in [-1,1]:pipe([(x+d*r,3.94,.89),(x+d*r,3.94,1.32)],.038,rock[2])
        pipe([(x+.135*cos(i*pi/24),3.92,1.96+.135*sin(i*pi/24)) for i in range(49)],.023,rock[1])
        block((x,3.9,.89),(1.38,.31,.09),rock[1],.014)
        block((x,3.72,.45),(1.87,.51,.105),rock[2],.022)
        for d in [-.68,.68]:shaft(x+d,3.65,0,.405,.112)
        u=x-.95
        pipe([(u,3.88,3.15),(u,3.88,.19),(u,3.83,.123),(u,3.66,.061)],.053,bronze)
        for z in [.21,1,1.91,2.43]:
            turn(u,3.88,z,[(0,.063),(.041,.063)],metal)
            block((u,3.955,z+.02),(.26,.087,.043),metal)
        u=x+1.08
        pipe([(u,3.84,1.47),(u,3.84,2.06),(u,3.48,2.06),(u,3.48,1.87)],.019,metal)
        pipe([(u,3.84,1.62),(u,3.48,2.06)],.013,metal)
        for j in range(8):
            a=j*pi/4
            turn(u+.128*cos(a),3.48+.128*sin(a),1.79,[(0,.012),(.035,.018),(.085,.001)],metal,8)
    for y in [-5.36,-.86,3.64]:
        for dy in [-.25,0,.25]:shaft(4.655,y+dy,.28,2.12,.082)
        for dy in [-.32,.32]:shaft(4.87,y+dy,.28,2.12,.078)
    for y in [-3.11,1.39]:
        for j in range(-6,7):
            for d in [-1,1]:
                for z,k in [(.365,1),(.745,-1)]:
                    pipe([(4.98,y+j*.295+d*(.078+.07*cos(a)*math.exp(-a*.19)),z+k*.078*sin(a)*math.exp(-a*.19)) for a in [i*.28 for i in range(32)]],.007,metal)
    vs=[];fs=[]
    for i in range(380):
        x,y=R(-4,4.7),3.41-R(0,1)**3*2.9
        if i%3==0:x,y=4.68-R(0,1)**3*2,R(-3,3)
        a=R(0,2*pi);r=R(.027,.075);j=len(vs)
        for u,v,h in [(-1,0,.1),(-.25,.46,.17),(1,0,.29),(-.18,-.5,.21),(0,0,0)]:
            vs.append((x+r*(u*cos(a)-v*sin(a)),y+r*(u*sin(a)+v*cos(a)),.001+r*h))
        fs.extend([(j+k,j+(k+1)%4,j+4) for k in range(4)])
    mesh('Wet leaf litter',vs,fs,b.data.materials['Virginia creeper.003'])

