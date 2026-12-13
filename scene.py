"""Centimetre-scale geometry and camera choreography for a common dandelion."""
from pathlib import Path
import json
import math
import random

import numpy as np
from anthesis import write_head

TAU = math.tau
GOLD = math.pi * (3 - math.sqrt(5))
UP = np.array((0., 0., 1.))
rng = random.Random(51709)
PETAL, BRACT, FIBRE, FRUIT, BEAK, GRASS, WOOD, EARTH, POLLEN, DEW, STEM = range(1, 12)


def vec(x, y, z):
    return np.array((x, y, z), dtype=float)


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def smooth(a, b, x):
    q = min(1., max(0., (x - a) / (b - a)))
    return q*q*(3-2*q)


def mix(a, b, t):
    return a * (1-t) + b * t


def rgb(hexcolor):
    s = np.frombuffer(bytes.fromhex(hexcolor), dtype=np.uint8) / 255.
    return np.where(s <= .04045, s/12.92, ((s+.055)/1.055)**2.4)


def orientation(z, roll=0.):
    z = unit(z)
    ref = vec(0, 1, 0) if abs(z[1]) < .94 else vec(1, 0, 0)
    x = unit(np.cross(ref, z))
    y = np.cross(z, x)
    return np.column_stack((x*math.cos(roll)+y*math.sin(roll),
                            y*math.cos(roll)-x*math.sin(roll), z))


def transform(pos=(0, 0, 0), rotation=None, scale=(1, 1, 1)):
    m = np.eye(4)
    m[:3, :3] = np.diag(scale) if rotation is None else rotation @ np.diag(scale)
    m[:3, 3] = pos
    return m


class Mesh:
    def __init__(self, name, layer="subject", morph=False):
        self.name, self.layer, self.morph = name, layer, morph
        self.points, self.colors, self.info, self.faces = [], [], [], []
        self.pose1, self.pose2 = [], []

    def add(self, p, color, kind, along=.5, across=.5, poses=None):
        i = len(self.points)
        self.points.append(p)
        self.colors.append(color)
        self.info.append((kind, along, across))
        if self.morph:
            a, b = poses if poses is not None else (p, p)
            self.pose1.append(a)
            self.pose2.append(b)
        return i

    def grid(self, start, rows, cols, wrap=False):
        for y in range(rows-1):
            for x in range(cols if wrap else cols-1):
                n = (x+1) % cols
                a, b = start+y*cols+x, start+y*cols+n
                self.faces.extend(((a,b,b+cols), (a,b+cols,a+cols)))

    def tube(self, points, radii, colors, kind, sides=7, rib=0., poses=None):
        """Oriented tapered tube. Alternate rings can follow independent morph paths."""
        def rings(path):
            path = np.array(path)
            tangents = np.gradient(path, axis=0)
            f = orientation(tangents[0])[:, 0]
            result = []
            for j, (p, tangent) in enumerate(zip(path, tangents)):
                z = unit(tangent)
                f = unit(f-z*np.dot(f, z))
                g = np.cross(z, f)
                for k in range(sides):
                    ang = TAU*k/sides
                    r = radii[j] * (1 - rib * (k % 2))
                    result.append(p+r*(f*math.cos(ang) + g*math.sin(ang)))
            return result
        first = len(self.points)
        base = rings(points)
        if poses is not None:
            p1, p2 = rings(poses[0]), rings(poses[1])
        for i, p in enumerate(base):
            j, k = divmod(i, sides)
            col = colors[j] * (1 if k % 2 == 0 else 1-rib*.65)
            self.add(p, col, kind, j/(len(points)-1), k/sides,
                     (p1[i], p2[i]) if poses is not None else None)
        self.grid(first, len(points), sides, True)

    def save(self, directory):
        p = np.asarray(self.points, dtype=np.float32)
        tris = np.asarray(self.faces, dtype=np.uint32).reshape((-1,3))
        def normals(coords):
            area = np.cross(coords[tris[:,1]]-coords[tris[:,0]],
                            coords[tris[:,2]]-coords[tris[:,0]])
            normal = np.zeros_like(coords)
            for k in range(3):
                np.add.at(normal, tris[:, k], area)
            return normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-14)
        n = normals(p)
        attr = np.column_stack((p,n,self.colors,self.info)).astype('<f4')
        attr.tofile(directory / (self.name+'.verts'))
        tris.astype('<u4').tofile(directory / (self.name+'.tris'))
        if self.morph:
            a,b = (np.asarray(s,dtype=np.float32) for s in (self.pose1,self.pose2))
            np.column_stack((a-p,normals(a)-n,b-p,normals(b)-n)).astype('<f4').tofile(
                directory/(self.name+'.morph'))
        return dict(name=self.name,layer=self.layer,morph=self.morph,indices=int(tris.size))


def receptacle():
    m=Mesh('receptacle')
    angles=35
    for j in range(15):
        a=-math.pi/2+.01+(math.pi-.02)*j/14
        for k in range(angles):
            q=TAU*k/angles
            p=vec(.39*math.cos(a)*math.cos(q),.39*math.cos(a)*math.sin(q),.30*math.sin(a)+.12)
            c=mix(rgb('81865C'),rgb('DDD8A9'),(math.sin(a)+1)/2)*rng.uniform(.91,1.06)
            m.add(p,c,BRACT,j/14,k/angles)
    m.grid(0,15,angles,True)
    return m


def make_seed(index, hero=False):
    """One achene, its beak and a pappus with packed, tip-free and deployed poses."""
    m = Mesh('achene_%02d' % index, morph=True)
    offset = vec(rng.uniform(-.048,.048), rng.uniform(-.045,.045), 0)
    length = rng.uniform(.30,.37)
    tan = mix(rgb('755A3C'), rgb('A28352'), rng.random())
    rings = (.004,.025,.039,.043,.039,.027,.014,.008)
    axis = [offset*.25*(j/7)**1.4+UP*length*(j/7) for j in range(8)]
    m.tube(axis, rings, [tan*(.68+.46*math.sin(.22+j*.38)) for j in range(8)],
           FRUIT, 20, .29)
    for i in range(54 if hero else 28):
        a = i*GOLD
        d = vec(math.cos(a),math.sin(a),0)
        u = rng.uniform(.40,.94)
        radius = .042*(1-.66*smooth(.52,1,u))
        p = UP*length*u+offset*.25*u**1.4+d*radius
        m.tube([p,p+d*.005+UP*.012,p+d*.009+UP*rng.uniform(.018,.034)],
               [.0057,.0034,.00035], [tan*.8,tan,tan*1.14], FRUIT, 3)

    reach = rng.uniform(.90,1.08)
    hub = offset+UP*(length+reach)
    shut_hub = offset*.45+UP*(length+.695*reach)
    def beak(to):
        return [mix(axis[-1],to,j/6) + vec(.020,.014,0)*math.sin(j*math.pi/6) for j in range(7)]
    shut_bone=beak(shut_hub)
    m.tube(beak(hub), [.009,.0063,.0049,.0042,.0042,.0055,.009],
           [mix(rgb('9D8050'),rgb('DBCBA4'),j/6) for j in range(7)], BEAK, 7,
           poses=(shut_bone,shut_bone))
    count=93 if hero else rng.randint(69,84)
    tint0,white=rgb('B9AD91'),rgb('F4F1E5')
    lean=rng.uniform(-.13,.14)
    for j in range(count):
        theta=TAU*(j+rng.uniform(-.35,.35))/count
        d=vec(math.cos(theta),math.sin(theta),0)
        side=vec(-d[1],d[0],0)
        hair=rng.uniform(.585,.715)
        elevation=rng.uniform(.34,.62) + .09*math.sin(theta+lean)
        drift=rng.uniform(-.057,.069)
        kink=rng.uniform(-.034,.041)
        def shaft(u,furled=False,tip_free=False):
            angle=(.12+.05*math.sin(theta)) if furled else (math.pi/2-elevation)
            spread=hair*math.sin(angle)*u**1.10
            height=hair*math.cos(angle)*u + (.012 if furled else .052)*math.sin(math.pi*u)
            if tip_free:
                # Only the exposed distal length can bow away from the packed
                # brush. Integrate its tangent along an arc of constant length.
                free=max(0.,(u-.40)/.60)
                bend=.52+.19*math.sin(3*theta+lean)+.10*math.cos(5*theta)
                new_angle=angle+bend*free
                spread=hair*(min(.40,u)*math.sin(angle)+.60*(math.cos(angle)-math.cos(new_angle))/bend)
                height=hair*(min(.40,u)*math.cos(angle)+.60*(math.sin(new_angle)-math.sin(angle))/bend)
                height+=.012*math.sin(math.pi*u)
            fan=side*(drift*u*u+kink*u*math.sin(math.pi*u))*(.19 if furled else 1.)
            return (shut_hub if furled else hub) + d*spread + UP*height + fan
        samples=(0,.19,.40,.65,.84,1.)
        packed=[shaft(u,True) for u in samples]
        loose=[shaft(u,True,True) for u in samples]
        radius=rng.uniform(.00118,.00182)
        cols=[mix(tint0,white,k)*rng.uniform(.91,1.025) for k in (.30,.64,.84,.97,1,1)]
        m.tube([shaft(u) for u in samples], [radius*z for z in (1,1,.94,.79,.53,.18)],
               cols,FIBRE,3,poses=(packed,loose))
        if hero or j%5==1:
            for _ in range(5 if hero else 2):
                k=rng.uniform(.24,.91)
                sideward=rng.choice((-1,1))*rng.uniform(.009,.021)
                def barb(furled,tip_free=False):
                    end=shaft(k+.025,furled,tip_free)+side*sideward*(.3 if furled else 1.)+UP*.002
                    return [shaft(k,furled,tip_free),end]
                folded=barb(True)
                m.tube(barb(False),[radius*.39,radius*.07],[cols[-2],cols[-1]],FIBRE,3,
                       poses=(folded,barb(True,True)))
    return m


HEAD_Z=21.4
def stem_point(t):
    return vec(-.63*math.sin(t*math.pi)+.21*(1-t),
               .24*math.sin(t*math.pi*1.3)-math.sin(math.pi*1.3)*.24*t,HEAD_Z*t)


def stem_mesh():
    m=Mesh('scape')
    pts=[stem_point(i/34) for i in range(35)]
    for j,p in enumerate(pts):
        t=j/34
        rad=.178-.047*t+.018*t**9
        for k in range(27):
            a=TAU*k/27
            r=rad*(1+.015*math.cos(a*9+t*1.8))
            c=mix(rgb('63663B'),rgb('74914D'),t*.83)*(.90+.10*math.sin(a*8.1))
            m.add(p+vec(r*math.cos(a),r*math.sin(a),0),c,STEM,t,k/27)
    m.grid(0,35,27,True)
    # Fine sparse hairs just below the flower head.
    for i in range(225):
        t=rng.uniform(.76,.99); a=rng.random()*TAU
        d=vec(math.cos(a),math.sin(a),0)
        p=stem_point(t)+d*.137
        m.tube([p,p+d*.013+UP*.013,p+d*.022+UP*rng.uniform(.034,.078)],
               [.0019,.0014,.0004],[rgb('A4AE7D')]*3,BEAK,3)
    return m


def blade(m,x,y,z,h,w,dx,dy,hue,phase=0.,kind=GRASS,rows=6):
    """A folded grass blade with a midrib, changing section and curved tip."""
    span=math.hypot(dx,dy)
    if span<.01: dx=.01; span=.01
    sx,sy=-dy/span,dx/span
    start=len(m.points)
    lean=rng.uniform(.83,1.17); curl=rng.uniform(-.16,.15)
    for j in range(rows):
        u=j/(rows-1)
        cu=u*u*(.60+.4*u)
        cx=x+dx*cu+sx*curl*h*.07*math.sin(math.pi*u)
        cy=y+dy*cu+sy*curl*h*.07*math.sin(math.pi*u)
        cz=z+h*(u+.11*math.sin(u*math.pi)) - span*.15*u**4
        width=w*(.76+.24*math.sin(u*2.6))*max(.012,1-u**1.85)
        brightness=.48+.55*u**.66
        for k in range(3):
            f=k-1
            crease=(1-abs(f))*width*.31*lean
            p=(cx+sx*width*f-dx/span*crease,cy+sy*width*f-dy/span*crease,cz+crease*.32)
            m.add(p,hue*brightness*(1.04 if k==1 else (.89 if k==0 else 1.)),kind,u,phase)
    m.grid(start,rows,3)


def ground_z(x,y):
    return -.9+1.05*math.sin(x*.043+y*.016)*math.sin(y*.032)+.008*max(y-100,0)


def meadow():
    m=Mesh('meadow','field')
    palettes=[rgb(v) for v in ('344F3F','466344','71804A','55653A','778044','3E5B44','627B58',
                                '9C9564','446856','78905B','817E4C','678354')]
    for i in range(3550):
        x=rng.uniform(-72,92); y=rng.uniform(-11,142)
        if y<2.4 and -6<x<7: continue
        z=ground_z(x,y)
        h=rng.uniform(5.,19.)*(.91+.18*math.sin(x*.18+y*.09))
        if y<6 and -12<x<28: h*=.65
        color=rng.choice(palettes)*rng.uniform(.80,1.1)
        phase=rng.random()
        for j in range(rng.randint(5,10)):
            ang=rng.random()*TAU
            height=h*rng.uniform(.62,1.18)
            spread=rng.uniform(.08,.68)*height
            blade(m,x+rng.uniform(-.75,.75),y+rng.uniform(-.75,.75),z,
                  height,rng.uniform(.055,.178),spread*math.cos(ang),spread*math.sin(ang),
                  color*rng.uniform(.8,1.12),phase,rows=5)
            if j==0 and i%9==2 and 10<y<108:
                p=vec(x+spread*math.cos(ang),y+spread*math.sin(ang),z+height-spread*.15)
                rad=rng.uniform(.035,.083)
                start=len(m.points); cols=7
                for lat in range(5):
                    elevation=-1.53+lat*.765
                    for lon in range(cols):
                        a=TAU*lon/cols
                        n=vec(math.cos(elevation)*math.cos(a),math.cos(elevation)*math.sin(a),math.sin(elevation))
                        m.add(p+rad*n,rgb('C5D8B4'),DEW,1.,phase)
                m.grid(start,5,cols,True)
    # More distant tussocks and occasional soft seed panicles.
    for i in range(2600):
        x=rng.uniform(-175,185); y=rng.uniform(97,425);z=ground_z(x,y)
        h=rng.uniform(10,28); color=rng.choice(palettes)
        ang=rng.random()*TAU
        for j in range(3):
            q=ang+2.15*j
            blade(m,x,y,z,h*rng.uniform(.7,1.14),rng.uniform(.14,.33),6*math.cos(q),6*math.sin(q),
                  color,rng.random(),rows=3)
    for i in range(325):
        x=rng.uniform(-65,101); y=rng.uniform(6.5,182)
        if y<15 and -5<x<6: continue
        z=ground_z(x,y); h=rng.uniform(16,33);theta=rng.random()*TAU
        shift=vec(rng.uniform(-3,3),rng.uniform(-2.2,2.2),0)
        base=vec(x,y,z); top=base+shift+UP*h
        c=rng.choice(palettes); pale=mix(c,rgb('B9A16C'),rng.uniform(.3,.84))
        grain_axis=unit(vec(rng.uniform(-.42,.42),rng.uniform(-.40,.4),1.))
        length=rng.uniform(2.5,4.4)
        rachis_end=top+grain_axis*length
        m.tube([base,base+shift*.24+UP*h*.52,top,rachis_end],
               [.042,.026,.017,.008],[c*.55,c,pale*.76,pale],GRASS,5)
        airy=(i%3==1)
        for j in range(10 if airy else 12):
            u=j/(10 if airy else 12); a=theta+j*(2.38 if airy else 2.98)+rng.uniform(-.34,.34)
            d=vec(math.cos(a),math.sin(a),0)
            b=top+grain_axis*(u*length)
            if airy:
                at=b+d*(1.1-.59*u)*rng.uniform(.70,1.15)+UP*(.71-.3*u)
                m.tube([b,(b+at)*.5-UP*.04,at],[.009,.0065,.004],[c,pale*.79,pale],GRASS,3)
                direction=unit(d*.58+grain_axis*.79)
            else:
                at=b
                direction=unit(d*rng.uniform(.19,.46)+grain_axis*.94)
            glume=rng.uniform(.48,.79)*(1-.28*u)
            end=at+direction*glume
            m.tube([at,mix(at,end,.27),mix(at,end,.7),end,end+direction*rng.uniform(.25,.66)],
                   [.016,.053 if airy else .084,.037,.007,.0012],
                   [pale*.64,pale*.92,pale,pale*1.07,pale],GRASS,5)
    return m


def landscape():
    m=Mesh('land','field')
    greens=[rgb(s) for s in ('60693C','7B7C49','9A9864','54653F')]
    start=0; nx,ny=60,65
    for j in range(ny):
        y=-45+j*9
        for i in range(nx):
            x=-248+i*9
            h=ground_z(x,y)
            c=mix(greens[0],greens[1],.5+.5*math.sin(.05*x+.03*y))
            if y>160: c=mix(c,greens[2],.32)
            m.add((x,y,h),c*rng.uniform(.85,1.12),EARTH)
    m.grid(start,ny,nx)
    # Rolling field and an uneven tree line beyond the foreground meadow.
    for layer in range(3):
        start=len(m.points); count=220
        for j in range(3):
            for i in range(count):
                x=(i-count/2)*14
                y=490+layer*245+j*135
                ridge=19+layer*12+(17+5*layer)*math.sin(x*.006+layer*.94)+8*math.sin(x*.013+.7)
                h=(-10, ridge*.48, ridge)[j]+rng.uniform(-.65,.65)
                c=mix(rgb('596847'),rgb('A9A87C'),layer*.26+.15)
                m.add((x,y,h),c,EARTH)
        m.grid(start,3,count)
    # Distant copses follow the terrain. Each tree has an irregular, multi-lobed crown.
    tree_rng=random.Random(121)
    for layer in range(2):
        for i in range(270):
            x=tree_rng.uniform(-870,880); y=tree_rng.uniform(639,741)+layer*245
            stand=math.sin(x*.031+layer*.87)+.48*math.sin(x*.072+.26)
            if stand<.15 and tree_rng.random()<.88: continue
            u=(y-(490+245*layer))/135
            ridge=19+layer*12+(17+5*layer)*math.sin(x*.006+layer*.94)+8*math.sin(x*.013+.7)
            ground=(ridge*.48*(2-u)+ridge*(u-1)) if u>=1 else (-10*(1-u)+ridge*.48*u)
            r=tree_rng.uniform(3.7,10.5)
            base=vec(x,y,ground)
            m.tube([base,base+UP*r*.66,base+UP*r*1.2],[r*.13,r*.071,r*.028],
                   [rgb('525143')]*3,WOOD,5)
            tint=mix(rgb('354C3E'),rgb('688160'),tree_rng.random())
            for lobe in range(tree_rng.randint(6,10)):
                a=lobe*GOLD
                reach=r*tree_rng.uniform(.1,.85)
                center=base+vec(math.cos(a)*reach,math.sin(a)*reach,r*tree_rng.uniform(.9,1.65))
                rad=r*tree_rng.uniform(.40,.73)
                start=len(m.points);cols=8
                for j in range(6):
                    elev=-1.53+j*.61
                    for k in range(cols):
                        ang=TAU*k/cols
                        n=vec(math.cos(elev)*math.cos(ang),math.cos(elev)*math.sin(ang),math.sin(elev))
                        p=center+n*rad*tree_rng.uniform(.83,1.12)
                        m.add(p,tint*tree_rng.uniform(.81,1.17),WOOD)
                m.grid(start,6,cols,True)
    return m


def forked_grass():
    m=Mesh('split_blade')
    base=vec(1.65,1.30,-.15)
    tint=rgb('718C57')
    def axis(t):
        return base+vec(1.36*t*t+.30*math.sin(t*math.pi),.94*t,21.57*t-.37*t**4)
    for off,split in [(0.,False),(-1.,True),(1.,True)]:
        start=len(m.points)
        rows=23 if not split else 7
        for j in range(rows):
            t=j/(rows-1)
            u=mix(.943,1.,t) if split else .943*t
            if split:
                w=.034*(1-t**1.2)+.001
                center=axis(u)+vec(off*(.026+.022*t),0,-.054*t*int(off>0))
            else:
                w=.120*(.82+.18*math.sin(2.5*u))*(1-.52*u*u)
                center=axis(u)
            for k in range(5):
                v=(k-2)/2
                p=center+vec(w*v,.028*(1-abs(v)),.011*v)
                col=tint*(.49+.51*u)*(.84+.16*(1-abs(v)))
                m.add(p,col,GRASS,u,.61)
        m.grid(start,rows,5)
    return m

def scape_bend(t):
    gust=smooth(15.18,15.82,t)*(1-smooth(16.17,17.8,t))
    nod = smooth(1.45,5.25,t)*(1-smooth(6.7,10.5,t))
    lengthen = smooth(6.60,10.82,t)
    return vec(.053*math.sin(t*1.42)+.018*math.sin(3.16*t)+.17*gust-.29*nod,
               .027*math.sin(.94*t+.5)-.075*nod,.36*lengthen-.11*nod)


def head_matrix(t):
    lean=scape_bend(t)
    nod=smooth(1.55,5.32,t)*(1-smooth(6.85,10.46,t))
    axis=unit(vec(-.04+lean[0]*.19-.13*nod,-.20+lean[1]*.14-.09*nod,1))
    return transform(UP*HEAD_Z+lean,orientation(axis))


def seed_layout():
    result=[]
    # Upper-right fruit is in front of the crown, so its departure reads in silhouette.
    hero=unit(vec(.77,-.48,.67))
    total=193
    for i in range(total):
        h=1.-1.84*(i+.52)/total
        a=i*GOLD+rng.uniform(-.055,.055)
        radius=math.sqrt(1.-h*h)
        d=unit(vec(radius*math.cos(a),radius*math.sin(a),h+rng.uniform(-.025,.025)))
        if np.dot(d,hero)>.989: continue
        result.append((i%9,d,rng.random()*TAU,rng.uniform(.94,1.055),rng.uniform(-.075,.075)+.09*math.sin(a+.3),False))
    result.append((9,hero,1.34,1.08,-.15,True))
    return result


def seed_growth(t,seed):
    _,d,roll,size,delay,_=seed
    radial=unit(vec(d[0],d[1],0))
    outer=math.sqrt(np.clip((1-d[2])/1.86,0,1))
    side=-.57*d[0]+.31*d[1]
    splay=smooth(8.35+delay+.43*side-.17*outer,11.02+delay+.21*side-.03*outer,t)
    angle=mix(.012-.030*outer,math.acos(np.clip(d[2],-1.,1.)),splay)
    axis=UP*math.cos(angle)+radial*math.sin(angle)
    flat=radial*(.308*outer)+UP*(-.092+.262*(1-outer**2))
    sphere=vec(.392*d[0],.392*d[1],.295*d[2]+.12)
    anchor=mix(flat,sphere,splay)
    # Folded bundles rise through the old corollas at different heights. Keep
    # their insertion points on the receptacle while the beaks and hairs grow.
    clock=side+delay
    young=smooth(4.92,6.73,t)
    ripe=smooth(6.52+clock,9.18+clock,t)
    scale=size*(.065+.389*smooth(2.24,5.04,t)+.128*young+.418*ripe)
    return transform(anchor,orientation(axis,roll),(scale,)*3)


def folded_pappus(t,seed):
    direction,delay=seed[1],seed[4]
    outer=(1-direction[2])*.5
    side=-.57*direction[0]+.31*direction[1]
    closed=1.-smooth(8.11+delay+.66*side-.18*outer,10.55+delay+.39*side-.24*outer,t)
    exposed=smooth(7.02+delay+.71*side-.12*outer,8.51+delay+.65*side-.10*outer,t)
    return closed*(1.-exposed), closed*exposed


RELEASE=15.83
def hero_matrix(t,seed):
    planted=head_matrix(t)@seed_growth(t,seed)
    if t<=RELEASE: return planted
    start=head_matrix(RELEASE)@seed_growth(RELEASE,seed)
    age=t-RELEASE
    travel=age-.33*(1-math.exp(-age/.33))
    progress=smooth(0.,.85,age)
    drift=vec(4.35*travel+progress*(.23*math.sin(2.04*age)+.11*math.sin(4.2*age)),
              -.54*travel+progress*(.27*math.sin(1.84*age)-.11*math.sin(3.8*age)),
              .53*travel+progress*(.65*math.sin(1.49*age+.19)+.13*math.sin(3.63*age)))
    pos=start[:3,3]+drift
    initial=unit(start[:3,2])
    flight=unit(vec(.14+.20*math.sin(age*2.23)+.055*math.sin(age*5.2),-.08+.14*math.cos(age*2.0),1.))
    axis=unit(mix(initial,flight,smooth(0,1.15,age)))
    roll=seed[2]+.60*travel+.13*math.sin(age*2.3)
    # Preserve the exact initial basis as the seed leaves its socket, then let it roll.
    init_basis=start[:3,:3]/seed[3]
    roll_basis=orientation(axis,roll)
    ref=unit(mix(init_basis[:,0],roll_basis[:,0],smooth(0,.6,age)))
    ref=unit(ref-axis*np.dot(ref,axis))
    return transform(pos,np.column_stack((ref,np.cross(axis,ref),axis)),(seed[3],)*3)


def camera(t,hero):
    hm=hero_matrix(t,hero)
    parachute=(hm@np.array([0.,0.,1.37,1.]))[:3]
    closing=smooth(.75,5.8,t)
    bloom=smooth(8.06,10.95,t)
    wide_aim=vec(.39-.28*closing+.22*bloom,.015,HEAD_Z+.26+.12*closing+.31*bloom)
    wide_offset=vec(-1.48+.92*closing+.25*bloom,-22.3+.95*closing-.62*bloom,5.68-1.65*closing-.55*bloom)
    point=head_matrix(t)@np.array([.04,-.31-.23*bloom,.69+.42*closing-.28*bloom,1.])
    wide_lens=88.3+5.8*closing-11.2*bloom

    # Once the globe has opened, move continuously along the same sightline
    # toward the fruit. The first white fringe stays framed with the old crown.
    x=np.clip((t-10.87)/(14.52-10.87),0.,1.)
    push=x**3*(10.-15.*x+6.*x*x)
    study=smooth(11.83,15.4,t)
    close_aim=vec(.97+.24*study,-.21,HEAD_Z+.97+.12*study)
    previous=hero_matrix(max(RELEASE,t-.115),hero)@np.array([0.,0.,1.37,1.])
    track=previous[:3]+vec(.24,.06,-.24)
    close_aim=mix(close_aim,track,smooth(15.68,16.7,t))
    close_aim[0]-=7.15*smooth(18.72,19.94,t)
    close_aim[2]-=.25*smooth(18.45,20.,t)
    reveal=smooth(16.9,20.,t)
    aim=mix(wide_aim,close_aim,push)
    eye=aim+mix(wide_offset,vec(-.34,-14.8-3.7*reveal,1.58-1.05*reveal),push)
    lens=mix(wide_lens,99-32.5*reveal,push)
    focus_pt=mix(point[:3],parachute-vec(.01,0,.18),push)
    focus_pt=mix(focus_pt,aim+vec(1.0,83,2.5),smooth(19.14,19.99,t))
    fstop=mix(13.0+1.7*closing,13.6+1.5*reveal,push)
    forward=unit(aim-eye); right=unit(np.cross(forward,UP)); up=np.cross(right,forward)
    focus=max(1.,np.dot(focus_pt-eye,forward))
    return np.array([*eye,lens,*right,focus,*up,lens/(20*fstop),*forward,t],dtype=np.float32)


def build(directory, fps=24, length=20):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    rng.seed(51709)
    descriptions=write_head(directory,fps)
    def save(mesh):
        descriptions.append(mesh.save(directory))
    save(receptacle());save(stem_mesh());save(forked_grass())
    rng.seed(714519)
    for i in range(10): save(make_seed(i,i==9))
    seeds=seed_layout()
    rng.seed(149)
    save(meadow());save(landscape())
    frames=int(round(fps*length)); frame_data=[]; cameras=[]
    index=0
    for info in descriptions:
        name=info['name']
        count=sum(s[0]==int(name[-2:]) for s in seeds) if name.startswith('achene_') else 1
        info.update(start=index,instances=count);index+=count
    for f in range(frames):
        t=f/fps; head=head_matrix(t)
        row=[]
        for info in descriptions:
            name=info['name']
            values=[]
            if name in ('ray_florets','forked_styles','phyllaries','receptacle'):
                values=[(head,0,0,0,1)]
            elif name=='scape': values=[(np.eye(4),0,0,1,1)]
            elif name=='split_blade': values=[(np.eye(4),0,0,2,1)]
            elif name.startswith('achene_'):
                for seed in seeds:
                    if seed[0]!=int(name[-2:]): continue
                    m=hero_matrix(t,seed) if seed[5] else head@seed_growth(t,seed)
                    packed,loose=folded_pappus(t,seed)
                    values.append((m,packed,loose,0,1))
            else: values=[(np.eye(4),0,0,3 if name=='meadow' else 0,1)]
            for m,w1,w2,bend,visible in values:
                row.extend(m.T.ravel());row.extend((w1,w2,bend,visible))
        frame_data.append(row); cameras.append(camera(t,seeds[-1]))
    np.asarray(frame_data,dtype='<f4').tofile(directory/'instances.bin')
    np.asarray(cameras,dtype='<f4').tofile(directory/'cameras.bin')
    spec=dict(fps=fps,frames=frames,instanceCount=index,meshes=descriptions)
    (directory/'scene.json').write_text(json.dumps(spec,separators=(',',':')))
    return spec


if __name__=='__main__':
    import sys
    build(sys.argv[1])
