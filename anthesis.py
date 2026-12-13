"""Time-dependent botanical surfaces. Lengths are centimetres and times are seconds.

Each ligule has a fixed insertion and a material coordinate along its blade. Curvature
is integrated along that coordinate. A few tangled distal ligules have a split ring
below the lip of the involucre so they can break free without stretching their tubes.
"""
from pathlib import Path
import math

import numpy as np


def ease(lo, hi, value):
    u = np.clip((value - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def blend(a, b, weight):
    return a + (b - a) * weight


def linear(hex_value):
    srgb = np.frombuffer(bytes.fromhex(hex_value), dtype=np.uint8).astype(float) / 255
    return np.where(srgb > .04045, ((srgb + .055) / 1.055) ** 2.4, srgb / 12.92)


def normalized(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def directions(angle):
    return np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=-1)


def grid_indices(count, rows, cols, closed=False):
    base = np.arange(count * rows * cols, dtype='<u4').reshape(count, rows, cols)[:, :-1]
    left = base if closed else base[:, :, :-1]
    right = np.roll(base, -1, axis=2) if closed else base[:, :, 1:]
    return np.stack((left, right, right + cols, left, right + cols, left + cols), axis=-1).ravel()


def pack_surface(position, color, kind, u, v, normals=None):
    if normals is None:
        along = np.gradient(position, axis=1)
        across = np.gradient(position, axis=2)
        normals = normalized(np.cross(along, across))
    data = np.empty((*position.shape[:-1], 12), dtype='<f4')
    data[..., :3] = position
    data[..., 3:6] = normals
    data[..., 6:9] = color
    data[..., 9] = kind
    data[..., 10] = u
    data[..., 11] = v
    return data.reshape(-1, 12)


UP = np.array((0., 0., 1.))


class Corollas:
    count, rows, cols = 192, 52, 17

    def __init__(self):
        rng = np.random.default_rng(81471)
        n = self.count
        i = np.arange(n)
        self.r = r = np.sqrt((i + .4) / n)
        self.az = az = i * math.pi * (3 - math.sqrt(5)) + rng.uniform(-.075, .075, n)
        self.dir = directions(az)
        self.lateral = directions(az + math.pi / 2)
        self.root = self.dir * (.035 + .375 * r[:, None]) + (.13 + .15 * (1-r*r))[:, None] * UP
        self.length = (1.11 + 1.06 * r**.91) * rng.uniform(.86, 1.13, n)
        self.width = (.065 + .085 * r**.83) * rng.uniform(.85, 1.15, n)
        self.phase = rng.uniform(-math.pi, math.pi, n)
        self.skew = rng.normal(0.0, .66, n)
        self.twist = rng.uniform(-1., 1., n)
        self.tip_bend = rng.uniform(.63, 1.39, n)
        self.age = (.83 * (1 - r) + .61 * np.sin(az + .58)
                    + .24 * np.sin(az * 3 - .9) + rng.uniform(-.34, .34, n))
        self.tempo = rng.uniform(.86, 1.20, n)
        self.lean = rng.uniform(-.095, .095, n)
        self.y = np.linspace(0, 1, self.rows)[None, :]
        self.mid = (self.y[:, :-1] + self.y[:, 1:]) / 2
        self.v = np.linspace(-1, 1, self.cols)[None, None, :]
        self.stripe = rng.uniform(.65, 1.24, n)
        self.honey = blend(linear('C8830C'), linear('F6AD12'), rng.uniform(.12,.9,n)[:,None])
        self.gold = blend(linear('FFC520'), linear('FFDA35'), rng.uniform(.05,.97,n)[:,None])
        self.straw = blend(linear('755341'), linear('CFAC75'), rng.uniform(.01,.99,n)[:,None]**1.25)
        self.straw *= rng.uniform(.74,1.12,n)[:,None]
        self.fray = rng.uniform(0, 1, n)
        self.stigma_height = .51 + .63*(1-r)**.83 + rng.uniform(-.085,.14,n)
        self.stigma_roll = az + rng.uniform(-1.0, 1.0, n)
        self.stigma_spread = rng.uniform(.038,.073,n)
        self.settle_delay = -.45*np.cos(az+.34) + .16*np.sin(2*az-.65) + .13*np.sin(self.phase)
        self.tangled = np.zeros(n, dtype=bool)
        # Select a small contiguous snag by its position in the dry crown. Adjacent
        # tips do not necessarily originate from adjacent sockets on the receptacle.
        center = self.blades(6.34)[:, :, self.cols//2, :3]
        apex = center[i, np.argmax(center[...,2], axis=1)]
        distance = np.hypot(apex[:,0]+.28, apex[:,1]+.10) + .85*np.maximum(0.,1.43-apex[:,2])
        self.scraps = np.argsort(distance)[:15]
        self.tangled[self.scraps] = True
        self.seam = np.argmax(center[self.scraps,:,2] > 1.14, axis=1)
        self.above_seam = np.arange(self.rows)[None,:] > self.seam[:,None]

    def state(self, t):
        wilt = ease(.48 + self.age, 2.80 + self.age + .50*self.tempo, t)
        lift = ease(1.34 + self.age, 4.35 + self.age + .77*self.tempo, t)
        dry = ease(2.42 + self.age, 5.32 + self.age + .74*self.tempo, t)
        return wilt[:, None], lift[:, None], dry[:, None]

    def blades(self, t):
        n = self.count
        w, lift, dry = self.state(t)
        r, az = self.r[:, None], self.az[:, None]
        m, u, v = self.mid, self.y, self.v
        phase = self.phase[:, None]
        # At anthesis the strap is steep near its tube, then recurves under its own weight.
        shoulder = np.deg2rad(87 - 67 * r**.91)
        opening = (shoulder + (1.44 - shoulder)*np.exp(-m/.17)
                   - np.deg2rad(7 + 74*r**1.55)*m**1.68*self.tip_bend[:, None])
        tip = ease(.49, 1, m)
        loosened = opening - w * (.12 + 1.02*r) * tip
        shut = (1.61 + .22*m + .11*np.sin(phase + 4.8*m)*m
                + self.lean[:,None]*m)
        # A drying tip hooks back over its own base. Different tongues fold at different heights.
        hook = ease(.51 + .065*np.sin(phase), .94, m)
        warmup = self.age[:,None]
        brittle = dry*ease(5.86+.25*warmup,7.30+.24*warmup,t)
        # The phyllary contacts the proximal tube first. The unsupported, limp tip
        # only follows about a second later, so a moving bend runs down each ligule.
        contact = ease(.70+warmup+1.24*m**1.25,3.54+warmup+.52*self.tempo[:,None]+1.07*m,t)
        # The free end loses turgor before the base stands upright. Most tips
        # spill outward over the rim, with occasional sideways or inward folds.
        spill=np.where(self.fray[:,None]<.30,.72,-1.)
        fold=np.maximum(.78*w,dry)
        curl_angle=spill*fold*hook*(2.63+.59*np.sin(phase)+.38*np.sin(phase+12*m))
        pitch=blend(loosened,shut,contact)+curl_angle+.13*fold*hook*np.sin(14*m+phase)
        # The emptied tubes buckle below the lip while the distal papery straps
        # keep their wrinkles. Ripening reaches the sun-facing side first.
        settle = ease(6.87+self.settle_delay, 8.81+self.settle_delay+.18*self.tempo, t)
        settle = (settle * ~self.tangled)[:,None]
        hinges = ease(.04,.18,m) * (1.-ease(.52,.77,m))
        pitch += settle * hinges * 2.64*np.sin(3.35*2*np.pi*m + .38*phase)
        pitch += settle * (.17+.37*self.fray[:,None])*spill*hook
        corrugation=brittle*ease(.43,.88,m)
        pitch+=corrugation*(.10+.16*self.fray[:,None])*np.sin(35*m+phase+1.6*np.sin(9*m+phase))
        pitch+=.025*np.sin(2.07*t+az*1.03+3.1*m)*m**1.72*(1-.65*dry)
        yaw=(az+self.skew[:,None]*(.29+.20*w)*m
             +(.085*np.sin(6.7*m+phase)+.12*np.sin(3*az+.18))*m
             +(.27+1.62*self.twist[:,None])*fold*ease(.41,.86,m)
             +.12*fold*hook*np.sin(9.4*m+phase)
             +.12*corrugation*np.sin(29*m-phase)
             +.019*np.sin(2.93*t+az+2.6*m)*m**2)
        tangent = directions(yaw)*np.cos(pitch)[...,None] + np.sin(pitch)[...,None]*UP
        # The material shrivels modestly. Most of the silhouette change comes from bending.
        segment = self.length[:, None]*(1-.115*dry-.055*dry*m)/(self.rows-1)
        spine = np.concatenate((np.zeros((n,1,3)), np.cumsum(tangent*segment[...,None],axis=1)),axis=1)
        spine += self.root[:,None,:]
        long_axis = normalized(np.gradient(spine,axis=1))
        side = normalized(np.cross(UP, directions(az + self.skew[:,None]*.16*u + .11*dry*u)))
        side = normalized(side - long_axis*(side*long_axis).sum(-1,keepdims=True))
        face = normalized(np.cross(long_axis,side))
        twist = (self.twist[:,None]*(.68*u**1.25 + (1.22*dry+.71*w)*u**1.5)
                 + .32*dry*u*np.sin(10*u+phase))
        side,face = (side*np.cos(twist)[...,None]+face*np.sin(twist)[...,None],
                     face*np.cos(twist)[...,None]-side*np.sin(twist)[...,None])
        half = self.width[:,None]*.5*(.11+.89*ease(.055,.54,u))*(1-.30*u**5)*(1-.21*dry-(.28+.11*self.fray[:,None])*w)
        papery=brittle*ease(.36,.76,u)
        half*=1.-papery*(.14+.24*self.fray[:,None]+.085*np.sin(21*u+phase))
        roll = .24 + .95*(1-r)**2 + 2.18*np.maximum(.83*w,dry)*(.33+.67*u) + .48*w*np.sin(np.pi*u)**2
        roll+=papery*(.28+.46*np.sin(11*u+phase)**2)
        across = half[...,None] * np.sin(v*roll[...,None])/roll[...,None]
        cup = half[...,None] * (1-np.cos(v*roll[...,None]))/roll[...,None]
        veins = (.0015+.0012*dry[...,None])*np.cos(v*5*np.pi+.25*u[...,None]+phase[...,None]*.11)
        crinkle = (dry[...,None]*.014*u[...,None]**1.7
                   * np.sin(16*u[...,None] + 6*v + phase[...,None]) * (.45+.55*np.abs(v)))
        # Five shallow teeth cut the distal edge. Their bases stay continuous along the blade.
        # Stagger the five small teeth; a minority of exposed ligules have a nick at one corner.
        scallop=.5+.5*np.cos((v+1)*5*np.pi+.38*np.sin(phase[...,None]))
        nick=(.045*ease(.62,1.,v) * (self.fray[:,None,None]>.83))
        cut=(.024+.012*r[...,None])*scallop + .033*np.abs(v)**2.8
        cut+=.022*self.twist[:,None,None]*v+nick
        teeth=cut*u[...,None]**14
        pos = (spine[:,:,None,:] + across[...,None]*side[:,:,None,:]
               + (cup+veins+crinkle)[...,None]*face[:,:,None,:] - teeth[...,None]*long_axis[:,:,None,:])
        # Contact with the enclosing sleeve only acts below its rim. Distal tissue
        # stays free to curl, wrinkle and lean toward the shaded side of the head.
        height=pos[...,2]
        radius=np.linalg.norm(pos[...,:2],axis=-1)
        limit=.425-.115*ease(.15,1.20,height)
        clamp=np.minimum(1.,limit/np.maximum(radius,1e-8))
        proximal=(1.-ease(.48,.82,u))[...,None]
        snug=np.maximum(lift[...,None],ease(2.15,3.81,t)*proximal)
        contact=snug*(1.-ease(1.02,1.33,height))
        pos[...,:2]*=blend(1.,clamp,contact)[...,None]
        # Once the neighbouring dry sheets touch, an outward curl turns around the
        # bundle. Convert radial excess into a tangential slide about the rim.
        xy=pos[...,:2]
        radial=np.linalg.norm(xy,axis=-1)
        rim=.34+.075*self.fray[:,None,None]+.030*np.sin(self.phase)[:,None,None]
        excess=np.maximum(0.,radial-rim)
        packing=ease(.31,.93,dry)[...,None]*ease(.88,1.31,height)
        tangential=packing*excess*.85*np.where(self.twist[:,None,None]>0,1.,-1.)/rim
        c,sn=np.cos(tangential),np.sin(tangential)
        magnitude=(radial-.85*packing*excess)/np.maximum(radial,1e-10)
        px,py=xy[...,0].copy(),xy[...,1].copy()
        pos[...,0]=magnitude*(px*c-py*sn)
        pos[...,1]=magnitude*(px*sn+py*c)
        exposed=ease(1.01,1.70,height)*dry[...,None]
        pos[...,0]-=.12*exposed
        pos[...,1]+=.046*exposed
        # Shading follows each same material point through the deformation.
        pigment = .23+.77*u**.56
        fresh = blend(self.honey[:,None,:],self.gold[:,None,:],pigment[...,None])
        ochre = blend(linear('A9773D'),self.straw[:,None,:],(.29+.70*u)[...,None])
        edge = np.abs(v)**2
        parched = np.clip(dry[...,None]*(.60+.56*u[...,None]+.14*edge)
                          + .10*w[...,None]*u[...,None]**4,0,1)
        color = blend(fresh[:,:,None,:],ochre[:,:,None,:],parched[...,None])
        mottling = (.037*np.cos(5*np.pi*v + .32*np.sin(4*u[...,None]+phase[...,None]))
                    + .035*np.sin(12*u[...,None]+phase[...,None]+v*1.7))
        color *= (1 + self.stripe[:,None,None]*mottling + .10*dry[...,None]*np.sin(18*u[...,None]+3.7*v+phase[...,None]))[...,None]
        color *= (1-.32*dry[...,None]*u[...,None]**6*(.45+.55*self.fray[:,None,None]))[...,None]
        weathering=.12*np.sin(26*u[...,None]+phase[...,None]+3.4*v)*(.4+.6*np.abs(v))
        weathering-=.16*np.abs(v)**2*(.5+.5*np.cos(17*u[...,None]-phase[...,None]))
        color*=(1.+papery[...,None]*weathering)[...,None]
        return pack_surface(pos,color,1+.40*dry[...,None],u[...,None],(v+1)*.5).reshape(n,self.rows,self.cols,12)

    def petal_indices(self):
        triangles = grid_indices(self.count,self.rows,self.cols).reshape(self.count,self.rows-1,-1)
        next_vertex = self.count*self.rows*self.cols
        for j,(blade,row) in enumerate(zip(self.scraps,self.seam)):
            strip = triangles[blade,row]
            start = (blade*self.rows+row)*self.cols
            edge = (strip >= start) & (strip < start+self.cols)
            strip[edge] = next_vertex + j*self.cols + (strip[edge]-start)
        return triangles.ravel()

    def petals(self, t):
        blades = self.blades(t)
        scraps = blades[self.scraps]
        # Fold the interlocked scraps over one side of the lip. The separation
        # line is below the visible tips and the rest of each corolla stays put.
        variation = np.sin(self.phase[self.scraps])
        peel = ease(7.27+.11*variation,8.50+.07*variation,t)
        slip = ease(8.36,8.86,t)
        age = np.clip(t-8.78,0.,2.8)
        travel = age-.19*(1.-np.exp(-age/.19))
        flutter = ease(0.,.20,age)
        angle = 1.17*peel + .45*slip + 3.2*travel + .38*flutter*np.sin(9.*age)
        axis = np.array((.22,-.969,.114))
        axis /= np.linalg.norm(axis)
        pivot = np.array((-.36,-.16,1.20))
        offset = np.stack((-.17*peel-.13*slip-.65*travel+.10*flutter*np.sin(7.*age),
                           .02*peel+.36*travel+.07*flutter*np.sin(5.5*age),
                           .10*peel-.14*slip-7.8*travel),axis=-1)
        cosine,sine = np.cos(angle)[:,None,None,None],np.sin(angle)[:,None,None,None]
        def turn(vectors):
            return (vectors*cosine + np.cross(axis,vectors)*sine
                    + axis*np.sum(vectors*axis,axis=-1,keepdims=True)*(1.-cosine))
        scraps[...,:3] = pivot + turn(scraps[...,:3]-pivot) + offset[:,None,None,:]
        scraps[...,3:6] = turn(scraps[...,3:6])
        blades[self.scraps] = np.where(self.above_seam[:,:,None,None],scraps,blades[self.scraps])
        free_edge = scraps[np.arange(len(scraps)),self.seam]
        return np.concatenate((blades.reshape(-1,12),free_edge.reshape(-1,12)))

    def styles(self, t):
        w,lift,dry = self.state(t)
        r = self.r
        d = self.dir
        closed = lift[:,0]
        base = self.root + .025*d
        open_top = base + d*(.07+.20*r)[:,None] + UP*self.stigma_height[:,None]
        spent_top = d*(.06+.20*r)[:,None] + UP*(.75+.13*(1-r))[:,None]
        settle = ease(6.94+self.settle_delay, 9.16+self.settle_delay, t)
        spent_top += settle[:,None] * (.09*d - (.39+.12*r)[:,None]*UP)
        top = blend(open_top,spent_top,closed[:,None])
        lat = directions(self.stigma_roll)
        along = directions(self.stigma_roll+np.pi/2)
        sections = []
        for sign in (-1,1):
            # Two recurved stigmatic branches rise from the same pollen-bearing style.
            tip = top+lat*(sign*self.stigma_spread)[:,None]
            path = np.stack((base,blend(base,top,.64),top-.045*UP,
                             tip-.013*UP,tip+lat*(sign*.026)+UP*.036,
                             tip+lat*(sign*.054)+UP*.043,
                             tip+lat*(sign*.079)+UP*.025,
                             tip+lat*(sign*.076)-UP*.004),axis=1)
            sections.append(path)
        center=np.concatenate(sections,axis=0)
        axis=normalized(np.gradient(center, axis=1))
        guide=np.tile(d,(2,1))[:,None,:]
        side=normalized(guide-axis*(guide*axis).sum(-1,keepdims=True))
        face=normalized(np.cross(axis,side))
        a=np.arange(6)*2*np.pi/6
        normal=side[:,:,None,:]*np.cos(a)[None,None,:,None]+face[:,:,None,:]*np.sin(a)[None,None,:,None]
        radii=np.array((.009,.014,.017,.013,.012,.012,.010,.008))[None,:,None,None]
        p=center[:,:,None,:]+normal*radii
        z=np.linspace(0,1,8)[None,:,None]
        shade=blend(linear('B57A15'),linear('FFD958'),z[...,None])
        shade=blend(shade,linear('98754A'),np.tile(dry,(2,1))[:,:,None,None])
        return pack_surface(p,shade,9,z,a[None,None,:]/(2*np.pi),normal)


class Involucre:
    rows, cols = 27, 9

    def __init__(self):
        rng=np.random.default_rng(768)
        self.outer=np.arange(39)>=25
        self.count=len(self.outer)
        self.angle=np.concatenate((np.arange(25)*2*np.pi/25,
                                   (np.arange(14)+.33)*2*np.pi/14))
        self.angle+=rng.uniform(-.040,.040,self.count)
        self.phase=rng.uniform(-np.pi,np.pi,self.count)[:,None]
        self.var=rng.uniform(.87,1.13,self.count)[:,None]
        self.twist=rng.uniform(-.68,.68,self.count)[:,None]
        self.delay=(.29*np.sin(self.angle+.63)+rng.uniform(-.19,.19,self.count))[:,None]
        self.width=rng.uniform(.078,.110,self.count)[:,None]*np.where(self.outer[:,None],1.19,1.)
        self.outer_pitch=rng.uniform(-.89,.63,self.count)[:,None]
        self.outer_curl=rng.uniform(-.46,1.05,self.count)[:,None]
        self.outer_sweep=rng.uniform(-.62,.62,self.count)[:,None]
        self.dark=blend(linear('354E2E'),linear('60713C'),rng.uniform(0,1,self.count)[:,None])
        self.light=blend(linear('64834E'),linear('9FAD73'),rng.uniform(0,1,self.count)[:,None])
        self.u=np.linspace(0,1,self.rows)[None,:]
        self.v=np.linspace(-1,1,self.cols)[None,None,:]

    def leaves(self,t):
        u,v=self.u,self.v
        outer=self.outer[:,None]
        closed=ease(1.14+self.delay,4.62+self.delay,t)
        side=-.45*np.cos(self.angle[:,None]+.59)
        loosen=.052*ease(6.67+side+self.delay,8.35+side+self.delay,t)
        spread=ease(8.41+.42*side+self.delay,10.86+.30*side+self.delay,t)
        open_seed=loosen+(1.-loosen)*spread
        # Closed phyllaries make an elongated sleeve with an open, scalloped mouth.
        rr=(.175+.345*(1-np.exp(-u/.105))-.156*u+.018*np.sin(2*np.pi*u))*self.var
        zz=-.55+(1.84+.073*np.sin(self.phase))*u
        dr=np.diff(rr,axis=1);dz=np.diff(zz,axis=1)
        mid=(u[:,1:]+u[:,:-1])*.5
        a=np.arctan2(dz,dr)
        bloom_angle=np.deg2rad(24+34*mid**1.3)*(1-closed)
        reflex_angle=np.deg2rad(58+127*ease(.10,.99,mid))*open_seed
        turn=bloom_angle+reflex_angle
        length=np.hypot(dr,dz)
        radial=rr[:,:1]+np.concatenate((np.zeros((self.count,1)),np.cumsum(np.cos(a-turn)*length,axis=1)),axis=1)
        height=zz[:,:1]+np.concatenate((np.zeros((self.count,1)),np.cumsum(np.sin(a-turn)*length,axis=1)),axis=1)
        # The shorter outer whorl keeps its own recurved shape through this movement.
        a_outer=(1.03*np.exp(-mid/.21)+self.outer_pitch-.78*mid
                 +self.outer_curl*ease(.58,.98,mid))
        seg_outer=(1.09+.19*np.sin(self.phase))/(self.rows-1)
        outer_r=.172+np.concatenate((np.zeros((self.count,1)),np.cumsum(np.cos(a_outer)*seg_outer,axis=1)),axis=1)
        outer_z=-.54+np.concatenate((np.zeros((self.count,1)),np.cumsum(np.sin(a_outer)*seg_outer,axis=1)),axis=1)
        radial=np.where(outer,outer_r*(1-.027*closed),radial)
        height=np.where(outer,outer_z-.075*open_seed*u,height)
        yaw=(self.angle[:,None]+self.twist*(.36*u*u+.30*open_seed*u)
             +.039*np.sin(4*u+self.phase)+outer*self.outer_sweep*u**1.35)
        rad=directions(yaw)
        lat=directions(yaw+np.pi/2)
        center=rad*radial[...,None]+UP*height[...,None]
        tangent=normalized(np.gradient(center,axis=1))
        lat=normalized(lat-tangent*(lat*tangent).sum(-1,keepdims=True))
        outward=normalized(np.cross(lat,tangent))
        torsion=outer*(self.twist*1.65*u**1.32)
        lat,outward=(lat*np.cos(torsion)[...,None]+outward*np.sin(torsion)[...,None],
                     outward*np.cos(torsion)[...,None]-lat*np.sin(torsion)[...,None])
        # Broad bases overlap. Narrow tips remain individually visible.
        width=self.width*(.63+.52*ease(0,.29,u))*(1-.987*ease(.69,1.,u))
        thick=(.014+.014*(1-u))*(1-.85*u**7)
        rib=(1-np.abs(v))**2*thick[...,None]
        edge_wave=(.009+.008*outer[...,None])*np.sin(8*u[...,None]+self.phase[...,None]+v)*u[...,None]
        p=(center[:,:,None,:]+lat[:,:,None,:]*(width[...,None]*v)[...,None]
           +outward[:,:,None,:]*(rib + .015*(1-v*v)*np.sin(np.pi*u[...,None]) + edge_wave*v)[...,None])
        base=blend(self.dark[:,None,:],self.light[:,None,:],(.20+.55*u)[...,None])
        col=base[:,:,None,:]*(.87+.28*(1-np.abs(v))**2+.10*np.abs(v)**5)[...,None]
        veins=.05*np.cos(v*4*np.pi+.20*np.sin(9*u[...,None]+self.phase[...,None]))
        col=col*(1+veins)[...,None]
        # Glaucous margins, scattered weathering and a pigmented distal tip.
        wax=.11*outer[...,None]*np.abs(v)**3*(.45+.55*np.sin(np.pi*u[...,None]))
        col=blend(col,linear('BBC3A2'),wax[...,None])
        freckle=.965+.035*np.cos(23*u[...,None]+self.phase[...,None]+v*4.2)
        col*=freckle[...,None]
        rim=ease(.80+.066*np.sin(self.phase),.982,u)*(.35+.56*closed)
        col=blend(col,linear('81483C'),rim[...,None,None])
        return pack_surface(p,col,2,u[...,None],(v+1)*.5)


def write_head(directory, fps):
    directory=Path(directory)
    rays=Corollas()
    bracts=Involucre()
    parts=(
        ('ray_florets',rays.petals,rays.count,rays.rows,rays.cols,False,11.6),
        ('forked_styles',rays.styles,rays.count*2,8,6,True,9.95),
        ('phyllaries',bracts.leaves,bracts.count,bracts.rows,bracts.cols,False,11.6),
    )
    manifest=[]
    for name,evaluate,count,rows,cols,wrap,stop in parts:
        indices=rays.petal_indices() if name=='ray_florets' else grid_indices(count,rows,cols,wrap)
        indices.tofile(directory/(name+'.tris'))
        frames=math.ceil(stop*fps)+1
        with (directory/(name+'.frames')).open('wb') as stream:
            for f in range(frames):
                data=evaluate(f/fps)
                if f==0:
                    data.tofile(directory/(name+'.verts'))
                if not np.isfinite(data).all():
                    raise ValueError(f'Invalid geometry at frame {f} of {name}')
                data.tofile(stream)
        manifest.append(dict(name=name,layer='subject',morph=False,
                             animatedFrames=frames,indices=len(indices)))
    return manifest
