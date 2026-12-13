#include <metal_stdlib>
using namespace metal;

struct Vertex { packed_float3 p,n,color,info; };
struct Morph { packed_float3 p1,n1,p2,n2; };
struct Instance { float4x4 model; float4 control; };
struct Camera { float4 eyeLens,rightFocus,upAperture,forwardTime; };
struct Frame {
    Camera camera;
    Camera previousCamera;
    float4 size;          // width, height, inverse width, inverse height
    float4 lensSample;    // aperture sample, pixel jitter
    float4 sun;           // direction, intensity
    float4 shadowOrigin;
    uint4 counter;        // aperture sample, aperture count, frame, fractional shutter offset * 65535
};
struct Surface {
    float4 position [[position]];
    float3 world;
    half3 normal;
    half3 color;
    half tissueAge;
    half furled;
    float2 uv;
    uint kind [[flat]];
    float depth;
};
struct Quad { float4 position [[position]]; float2 uv; };
struct FieldPixel { half4 color [[color(0)]]; half inverseDistance [[color(1)]]; };

float hash21(float2 p) {
    float3 p3=fract(float3(p.xyx)*float3(.1031,.1030,.0973));
    p3+=dot(p3,p3.yzx+33.33);
    return fract((p3.x+p3.y)*p3.z);
}
float noise2(float2 p) {
    float2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
    return mix(mix(hash21(i),hash21(i+float2(1,0)),f.x),
               mix(hash21(i+float2(0,1)),hash21(i+1),f.x),f.y);
}
float ramp(float a,float b,float x) { return smoothstep(a,b,x); }

float3 displace(float3 p, float type, float time, float leafHeight) {
    if (type>.5 && type<1.5) {
        float gust=ramp(15.18,15.82,time)*(1.-ramp(16.17,17.8,time));
        float nod=ramp(1.45,5.25,time)*(1.-ramp(6.7,10.5,time));
        float extension=ramp(6.60,10.82,time);
        float3 bend=float3(.053*sin(time*1.42)+.018*sin(time*3.16)+.17*gust-.29*nod,
                           .027*sin(.94*time+.5)-.075*nod,.36*extension-.11*nod);
        p+=bend*pow(saturate(p.z/21.4),2.1);
    } else if(type>1.5 && type<2.5) {
        float gust=ramp(14.92,15.50,time)*(1.-ramp(16.2,18.0,time));
        p.x+=(.095*sin(.94*time+.4)+.90*gust+.07*sin(4.*time)*gust)*leafHeight*leafHeight;
        p.y+=.06*cos(time*1.3)*leafHeight*leafHeight;
    } else if(type>2.5) {
        float wind=.29*sin(time*1.08+p.x*.080+p.y*.043)+.15*sin(time*1.72-p.y*.096);
        float gust=ramp(14.7,15.65,time)*(1.-ramp(16.3,18.6,time));
        p.x+=(wind+.63*gust)*pow(saturate(p.z/20.),1.8);
        p.y+=.18*sin(.61*time+p.y*.079+p.x*.09)*pow(saturate(p.z/20.),1.6);
    }
    return p;
}
// Two additional sky directions sample occlusion between the folded surfaces.
constant float3 skyNorth = float3(-.442326,.147442,.884652);
constant float3 skyFront = float3(.214445,-.653071,.726302);
float4 directionalProjection(float3 world, float3 direction, constant Frame &f) {
    float3 l=normalize(direction);
    float3 right=normalize(cross(float3(0,0,1),l)), up=cross(l,right);
    float3 p=world-f.shadowOrigin.xyz;
    return float4(dot(p,right)/6.7,dot(p,up)/6.7,.5-dot(p,l)/22.,1.);
}
float4 lightProjection(float3 world,constant Frame &f) {
    return directionalProjection(world,f.sun.xyz,f);
}
Surface geometry(uint id, uint iid, device const Vertex *vertices,
                 device const Instance *instances, device const Morph *poses,
                 constant Frame &f, bool shadow,device const Instance *previous) {
    Vertex v=vertices[id]; Instance inst=instances[iid];
    Camera opt=f.camera;
    if(f.counter.w) {
        float lag=float(f.counter.w)/65535.;
        float4x4 last=previous[iid].model;
        for(uint k=0;k<4;k++) inst.model[k]=mix(inst.model[k],last[k],lag);
        opt.eyeLens=mix(opt.eyeLens,f.previousCamera.eyeLens,lag);
        opt.rightFocus=mix(opt.rightFocus,f.previousCamera.rightFocus,lag);
        opt.upAperture=mix(opt.upAperture,f.previousCamera.upAperture,lag);
        opt.forwardTime=mix(opt.forwardTime,f.previousCamera.forwardTime,lag);
    }
    float3 pos=v.p,n=v.n;
    if(inst.control.x+inst.control.y>.00001) {
        Morph m=poses[id];
        pos+=float3(m.p1)*inst.control.x+float3(m.p2)*inst.control.y;
        n+=float3(m.n1)*inst.control.x+float3(m.n2)*inst.control.y;
    }
    if(v.info.x>1.17 && v.info.x<1.46) {
        float fringe=smoothstep(.62,1.,v.info.y)*smoothstep(1.11,1.31,pos.z);
        float air=sin(4.5*opt.forwardTime.w+pos.y*3.)+.48*sin(6.7*opt.forwardTime.w+pos.x*2.7);
        pos.x+=.011*air*fringe;
        pos.z+=.006*air*fringe;
    }
    float3 world=displace((inst.model*float4(pos,1)).xyz,inst.control.z,opt.forwardTime.w,v.info.y);
    if(v.info.x>=3.0 && v.info.x<=5.0 && opt.forwardTime.w>14.68) {
        float t=opt.forwardTime.w;
        float gust=ramp(14.74,15.78,t)*(1.-.63*ramp(17.45,18.86,t));
        float tip=smoothstep(.03,.63,length(pos.xy));
        float bend=gust*tip*tip;
        float2 air=float2(.027*sin(3.1*t+world.y)+.018*sin(5.72*t+world.x*.46),
                          .019*cos(2.83*t+world.x));
        world.xy+=bend*air;
        world.z-=bend*(.022+.010*sin(4.1*t)+.010*cos(3.5*t+pos.y));
    }
    float3x3 rot=float3x3(inst.model[0].xyz,inst.model[1].xyz,inst.model[2].xyz);
    float3 normal=rot*(n/max(float3(dot(rot[0],rot[0]),dot(rot[1],rot[1]),dot(rot[2],rot[2])),float3(.000001)));
    Surface o;
    float3 d=world-opt.eyeLens.xyz;
    float depth=dot(d,opt.forwardTime.xyz);
    if(shadow) o.position=lightProjection(world,f);
    else {
        float2 xy=float2(dot(d,opt.rightFocus.xyz),dot(d,opt.upAperture.xyz));
        float2 focal=(opt.eyeLens.w/18.)*float2(1.,f.size.x/f.size.y);
        xy-=f.lensSample.xy*opt.upAperture.w*(1.-depth/opt.rightFocus.w);
        o.position=float4(xy*focal+2.*f.lensSample.zw*f.size.zw*depth,
                          (depth-.8)*2400./(2400.-.8), depth);
    }
    if(inst.control.w<.5) o.position=float4(-4.,-4.,2.,1.);
    o.furled=half(inst.control.x+inst.control.y);o.world=world; o.normal=half3(normalize(normal+1e-15)); o.color=half3(v.color);
    o.uv=v.info.yz;o.kind=uint(v.info.x+.5);o.tissueAge=half(saturate((v.info.x-float(o.kind))*2.5));o.depth=depth;
    return o;
}
vertex Surface objectVertex(uint id [[vertex_id]], uint iid [[instance_id]],
                    device const Vertex *v [[buffer(0)]], device const Instance *i [[buffer(1)]],
                    device const Morph *m [[buffer(2)]], constant Frame &f [[buffer(3)]],
                    device const Instance *prev [[buffer(4)]]) {
    return geometry(id,iid,v,i,m,f,false,prev);
}
vertex float4 shadowVertex(uint id [[vertex_id]], uint iid [[instance_id]],
                    device const Vertex *v [[buffer(0)]], device const Instance *i [[buffer(1)]],
                    device const Morph *m [[buffer(2)]], constant Frame &f [[buffer(3)]],
                    device const Instance *prev [[buffer(4)]]) {
    return geometry(id,iid,v,i,m,f,true,prev).position;
}
vertex Quad fullscreen(uint id [[vertex_id]]) {
    float2 uv=float2((id<<1)&2,id&2);
    return {float4(uv.x*2.-1.,1.-uv.y*2.,.99999,1.),uv};
}

float3 sky(float3 ray, constant Frame &f) {
    float h=saturate(ray.z*4.75+.045);
    float warm=pow(saturate(dot(ray, f.sun.xyz)*.63+.37),4.);
    float3 horizon=mix(float3(.62,.72,.69),float3(1.12,.76,.43),warm*.78);
    float3 high=float3(.19,.38,.52);
    float wisps=noise2(ray.xy*5./max(ray.z+.38,.23))*noise2(ray.xy*17./max(ray.z+.38,.23));
    float lanes=noise2(float2(atan2(ray.x,ray.y)*5.,ray.z*69.+8.3));
    return mix(horizon,high,h*.89)+float3(.16,.14,.095)*(wisps+.45*lanes);
}
fragment FieldPixel skyPixel(Quad q [[stage_in]],constant Frame &f [[buffer(3)]]) {
    float2 coord=float2(q.uv.x*2.-1.,1.-2.*q.uv.y);
    float3 ray=normalize(f.camera.forwardTime.xyz+
        f.camera.rightFocus.xyz*coord.x*18./f.camera.eyeLens.w+
        f.camera.upAperture.xyz*coord.y*18./f.camera.eyeLens.w*f.size.y/f.size.x);
    return {half4(half3(sky(ray,f)),1.h),half(1./2300.)};
}
float visibility(float3 p,constant Frame &f,depth2d<float> shadow) {
    float4 proj=lightProjection(p,f);
    float2 st=proj.xy*float2(.5,-.5)+.5;
    if(any(st<.001)||any(st>.999)||proj.z<.01||proj.z>.99) return 1.;
    constexpr sampler ss(coord::normalized,address::clamp_to_edge,filter::linear,compare_func::less_equal);
    float bias=.00038;
    float a=shadow.sample_compare(ss,st,proj.z-bias);
    float b=shadow.sample_compare(ss,st+float2(.00052,.00034),proj.z-bias);
    float c=shadow.sample_compare(ss,st+float2(-.00030,.00058),proj.z-bias);
    float d=shadow.sample_compare(ss,st+float2(-.00058,-.00041),proj.z-bias);
    return (a+b+c+d)*.25;
}
float localOcclusion(float3 position, float3 direction, depth2d<float> depth, constant Frame &f) {
    float4 projected=directionalProjection(position,direction,f);
    float2 uv=projected.xy*float2(.5,-.5)+.5;
    if(any(uv<.012)||any(uv>.988)||projected.z<.02||projected.z>.98) return 0.;
    constexpr sampler nearest(coord::normalized,address::clamp_to_edge,filter::nearest);
    const float2 disk[6]={float2(.12,.22),float2(-.49,-.13),float2(.81,-.29),
                          float2(-.21,.86),float2(-.79,.44),float2(.25,-.78)};
    float amount=0.;
    for(int k=0;k<6;k++) {
        float z=depth.sample(nearest,uv+disk[k]*.0040);
        float gap=(projected.z-z)*22.;
        amount+=smoothstep(.012,.091,gap)*(1.-smoothstep(.74,2.20,gap));
    }
    return amount/6.;
}
float3 tissueNormal(Surface s,float3 n) {
    float u=s.uv.x,v=s.uv.y;
    float height;
    if(s.kind==1) {
        float ribs=cos(10.*M_PI_F*v+.47*sin(8.*u)+.14*sin(23.*u+3.*v));
        height=(.00063+.00063*s.tissueAge)*ribs;
        height+=.00095*noise2(float2(v*17.,u*63.));
    } else if(s.kind==2 || s.kind==11) {
        height=.0016*cos(9.*M_PI_F*v+.54*sin(9.*u))
               +.0019*noise2(float2(v*15.+1.8,u*44.));
    } else if(s.kind==4) {
        height=.0007*sin(v*8.*M_PI_F+1.6*u)+.0011*noise2(float2(v*28.,u*29.));
    } else return n;
    float3 dx=dfdx(s.world),dy=dfdy(s.world);
    float3 ru=cross(dy,n),rv=cross(n,dx);
    float area=dot(dx,ru);
    if(abs(area)<1.e-9) return n;
    float3 gradient=(dfdx(height)*ru+dfdy(height)*rv)/area;
    gradient*=min(1.,.34/(length(gradient)+1.e-4));
    return normalize(n-gradient);
}
float3 illuminate(Surface s,constant Frame &f,float shadow,float occlusion) {
    float3 p=s.world;
    float3 eye=normalize(f.camera.eyeLens.xyz-p);
    float3 n=normalize(float3(s.normal)+1e-8);
    bool underside=dot(n,eye)<0.;
    if(underside) n=-n;
    if(s.kind==1 || s.kind==2 || s.kind==4 || s.kind==11) n=tissueNormal(s,n);
    float3 l=f.sun.xyz;
    float lit=max(0.,dot(n,l)), trans=max(0.,dot(-n,l));
    float3 base=float3(s.color);
    float up=n.z*.5+.5;
    float3 ambient=mix(float3(.125,.166,.144),float3(.39,.46,.51),up);
    float weight=(s.kind==3||s.kind==5)?.48:.78;
    ambient*=1.-weight*occlusion;
    ambient+=float3(.061,.039,.012)*occlusion;
    float3 sunColor=float3(1.27,.94,.66)*f.sun.w;
    float3 halfV=normalize(eye+l);
    float glossy=pow(saturate(dot(n,halfV)),23.);
    float wrap=lit;
    float3 result;
    if(s.kind==1 || s.kind==2 || s.kind==6 || s.kind==11) {
        bool petal=s.kind==1;
        float transmission=petal?mix(.69,.41,float(s.tissueAge)):(s.kind==11?.18:.48);
        float diffuse=lit*.90+trans*transmission;
        if(petal) {
            float ribs=cos(s.uv.y*10.*M_PI_F+.38*sin(s.uv.x*6.3)+.3*p.x);
            float tissue=noise2(float2(s.uv.y*13.4,s.uv.x*64.0)+float2(7.8,2.1));
            base*=.96+.031*ribs+.050*(tissue-.5);
            // Outer ligules often have a muted longitudinal band on the reverse.
            if(underside) {
                float band=exp(-11.*pow((s.uv.y-.49),2.))*ramp(.19,.62,s.uv.x);
                base*=mix(float3(1),float3(.78,.65,.74),band*(1.-s.tissueAge*.57));
            }
        } else if(s.kind==2 || s.kind==11) {
            base*=.965+.06*noise2(float2(s.uv.y*33.,s.uv.x*5.)+p.xy*.42);
        }
        float bounce=(petal?.12:.08)*(1.-.77*occlusion);
        result=base*(ambient+sunColor*(bounce+diffuse*(.15+.85*shadow))+
               float3(.095,.064,.029)*(1.-up)*(1.-.69*occlusion));
        if(petal) result*=.53+.47*sqrt(s.uv.x);
        result+=sunColor*glossy*shadow*(petal?mix(.043,.014,float(s.tissueAge)):.043);
        if(s.kind==6) {
            float patch=.72+.42*noise2(p.xy*.088+float2(.2,.5))+.08*sin(p.y*.32+p.x*.12);
            result*=patch;
        }
    } else if(s.kind==12) {
        float fresnel=.05+.82*pow(1.-saturate(dot(n,eye)),3.5);
        result=base*(.32+.58*lit)+float3(.49,.58,.52)*fresnel;
        result+=sunColor*(pow(saturate(dot(n,halfV)),88.)*9.+.07*glossy);
    } else if(s.kind==10) {
        float fresnel=pow(1.-saturate(dot(n,eye)),3.);
        result=float3(.14,.26,.13)*(.6+fresnel)+sunColor*(pow(saturate(dot(n,halfV)),19.)*43.+fresnel*.24);
    } else if(s.kind==3 || s.kind==5) {
        float rim=1.-abs(dot(n,eye));
        float halo=.18+.40*max(trans,lit)+.30*rim*rim;
        result=base*(ambient*.84+sunColor*(.16+halo*(.30+.70*shadow)));
        result+=sunColor*pow(saturate(dot(n,halfV)),18.)*.235*shadow;
        // Only the tips of a furled brush see the sky. Its interior takes on the
        // green-grey and ochre bounce of the bracts and fruit immediately around it.
        float sheltered=float(s.furled)*(1.-.73*smoothstep(.15,.95,s.uv.x));
        result*=mix(float3(1),float3(.43,.48,.49),sheltered);
        result*=1.-.12*occlusion;
    } else {
        result=base*(ambient+sunColor*(.13+wrap*(.27+.73*shadow)));
        result+=sunColor*glossy*shadow*(s.kind==4?.055:.022);
        if(s.kind==8) {
            result*=.77+.31*noise2(p.xy*.14)+.11*noise2(p.xy*.75);
        }
    }
    float haze=(1.-exp(-max(0.,s.depth-55.)/990.))*.65;
    return mix(result, float3(.48,.54,.45),haze);
}
fragment half4 subjectPixel(Surface s [[stage_in]],constant Frame &f [[buffer(3)]],
                            depth2d<float> shadow [[texture(0)]],
                            depth2d<float> north [[texture(1)]],depth2d<float> front [[texture(2)]]) {
    float t=f.camera.forwardTime.w;
    float passing=ramp(2.75,4.62,t)*(1.-ramp(5.92,7.6,t));
    float edge=noise2(float2(s.world.x*.63+t*.47,s.world.z*.58+t*.16));
    float movingShadow=1.-.37*passing*smoothstep(.25,.78,edge);
    float shade=.56*localOcclusion(s.world,skyNorth,north,f)+.44*localOcclusion(s.world,skyFront,front,f);
    return half4(half3(illuminate(s,f,visibility(s.world,f,shadow)*movingShadow,shade)),1.h);
}
fragment FieldPixel fieldPixel(Surface s [[stage_in]],constant Frame &f [[buffer(3)]]) {
    float3 p=s.world;
    // Light through an irregular hedgerow falls in pools across the grass.
    float pool=.47+.23*sin(p.x*.091+p.y*.047+p.z*.054)
              +.17*sin(p.y*.072-p.x*.043)+.18*(noise2(p.xy*.072)-.45);
    float sun=smoothstep(.45,.77,pool);
    float3 shade=mix(float3(.11,.22,.25),float3(1.10,1.02,.88),sun);
    shade=mix(shade,float3(.88,.93,.90),smoothstep(130.,550.,p.y));
    float3 c=illuminate(s,f,1.,0.);
    return {half4(half3(c*shade),1.h),half(1./max(s.depth,.8))};
}

kernel void blurField(texture2d<half,access::sample> color [[texture(0)]],
                      texture2d<half,access::sample> depth [[texture(1)]],
                      texture2d<half,access::write> dest [[texture(2)]],
                      constant Frame &f [[buffer(0)]],uint2 px [[thread_position_in_grid]]) {
    if(any(px>=uint2(f.size.xy))) return;
    constexpr sampler ss(coord::normalized,address::clamp_to_edge,filter::linear,mip_filter::linear);
    float2 uv=(float2(px)+.5)*f.size.zw;
    // A grass tip narrower than a defocus disc has subpixel depth coverage.
    // Filter reciprocal depth over a lens-sized footprint to avoid cut-out silhouettes.
    float foot=mix(.034,.0045,smoothstep(19.02,19.94,f.camera.forwardTime.w))*f.size.x;
    float inverseDepth=float(depth.sample(ss,uv,level(log2(max(1.,foot)))).r);
    float radius=abs(inverseDepth-1./f.camera.rightFocus.w)*f.size.x*f.camera.eyeLens.w/36.*f.camera.upAperture.w;
    float minimum=mix(f.size.x*.004,1.,smoothstep(18.8,19.95,f.camera.forwardTime.w));
    radius=clamp(radius,minimum,f.size.x*.080);
    float lod=clamp(log2(max(1.,radius*.35)),0.,7.);
    float2 motion=0.;
    if(f.camera.forwardTime.w>14.86) {
        float2 ndc=float2(uv.x*2.-1.,1.-uv.y*2.);
        float3 ray=f.camera.forwardTime.xyz + ndc.x*18./f.camera.eyeLens.w*f.camera.rightFocus.xyz
                  + ndc.y*18./f.camera.eyeLens.w*f.size.y/f.size.x*f.camera.upAperture.xyz;
        float3 wp=f.camera.eyeLens.xyz+ray/max(inverseDepth,.00042);
        Camera prior=f.previousCamera;
        float3 offset=wp-prior.eyeLens.xyz;
        float zz=max(.8,dot(offset,prior.forwardTime.xyz));
        float2 prevUV=.5+float2(dot(offset,prior.rightFocus.xyz),
                         -dot(offset,prior.upAperture.xyz)*f.size.x/f.size.y)*prior.eyeLens.w/(36.*zz);
        motion=(prevUV-uv)*.5*smoothstep(14.86,15.59,f.camera.forwardTime.w);
    }
    float3 sum=0;
    const int taps=60;
    for(int j=0;j<taps;++j) {
        float a=j*2.39996323+.14;
        float r=sqrt((j+.5)/taps);
        float2 d=float2(cos(a),sin(a))*radius*r*f.size.zw;
        sum+=float3(color.sample(ss,uv+d+motion*fract(j*.381966+.17),level(lod)).rgb);
    }
    dest.write(half4(half3(sum/taps),1.h),px);
}
kernel void accumulate(texture2d<half,access::read> sample [[texture(0)]],
                       texture2d<half,access::read_write> accum [[texture(1)]],
                       constant Frame &f [[buffer(0)]],uint2 px [[thread_position_in_grid]]) {
    if(any(px>=uint2(f.size.xy))) return;
    float4 c=float4(sample.read(px))/float(f.counter.y);
    if(f.counter.x>0) c+=float4(accum.read(px));
    accum.write(half4(c),px);
}
float3 tone(float3 c) {
    c=max(c,float3(0));
    // A soft photographic shoulder maintains detail in the sunlit ligules and pappi.
    c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);
    return clamp(c,0.,1.);
}
kernel void finish(texture2d<half,access::read> back [[texture(0)]],
                   texture2d<half,access::read> front [[texture(1)]],
                   texture2d<float,access::write> output [[texture(2)]],
                   constant Frame &f [[buffer(0)]],uint2 px [[thread_position_in_grid]]) {
    if(any(px>=uint2(f.size.xy))) return;
    float2 uv=(float2(px)+.5)*f.size.zw;
    float4 subject=float4(front.read(px));
    float3 c=subject.rgb+(1.-saturate(subject.a))*float3(back.read(px).rgb);
    float2 centered=(uv-.5)*float2(1.14,.91);
    c*=1.02-.30*dot(centered,centered);
    c=tone(c);
    c=select(1.055*pow(c,float3(1./2.4))-.055,12.92*c,c<=.0031308);
    float grain=hash21(float2(px)+float2(f.counter.z*14.14,f.counter.z*8.78))-.5;
    c+=grain*.0055;
    output.write(float4(saturate(c),1),px);
}
