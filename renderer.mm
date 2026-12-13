// A small offscreen Metal renderer. A physical lens is sampled for each subject frame.
// All meshes, motion and daylight controls come from scene.py.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <simd/simd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using V4 = simd_float4;
struct Camera { V4 eyeLens, rightFocus, upAperture, forwardTime; };
struct Frame { Camera camera, previousCamera; V4 size, lensSample, sun, shadowOrigin; simd_uint4 counter; };
struct Group {
    id<MTLBuffer> vertices, indices, morphs;
    NSData *animation;
    NSUInteger indexCount, firstInstance, count, animatedFrames;
    bool field;
};

static void die(NSString *s) {
    fprintf(stderr,"%s\n",s.UTF8String); exit(1);
}
static NSData *readFile(NSString *path) {
    NSError *err=nil;
    NSData *d=[NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:&err];
    if(!d) die([NSString stringWithFormat:@"%@ — %@",path,err.localizedDescription]);
    return d;
}
static id<MTLTexture> texture(id<MTLDevice> d, MTLPixelFormat format, int w, int h,
                               MTLTextureUsage usage, bool mipmaps=false) {
    auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:mipmaps];
    desc.usage=usage; desc.storageMode=MTLStorageModePrivate;
    id<MTLTexture> tex=[d newTextureWithDescriptor:desc];
    if(!tex) die(@"Texture allocation failed");
    return tex;
}
static void colorAttachment(MTLRenderPassColorAttachmentDescriptor *a, id<MTLTexture> tex,
                            MTLClearColor color, bool clear=true) {
    a.texture=tex; a.loadAction=clear?MTLLoadActionClear:MTLLoadActionDontCare;
    a.storeAction=MTLStoreActionStore; a.clearColor=color;
}
static void depthAttachment(MTLRenderPassDepthAttachmentDescriptor *a,id<MTLTexture> tex,bool keep=false) {
    a.texture=tex; a.loadAction=MTLLoadActionClear; a.clearDepth=1.;
    a.storeAction=keep?MTLStoreActionStore:MTLStoreActionDontCare;
}
static id<MTLRenderPipelineState> pipeline(id<MTLDevice> dev,id<MTLLibrary> lib,
                                    NSString *vs,NSString *fs,bool field=false) {
    auto desc=[MTLRenderPipelineDescriptor new];
    desc.vertexFunction=[lib newFunctionWithName:vs];
    if(fs) {
        desc.fragmentFunction=[lib newFunctionWithName:fs];
        desc.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA16Float;
        if(field) desc.colorAttachments[1].pixelFormat=MTLPixelFormatR16Float;
    }
    desc.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
    NSError *err=nil;
    id<MTLRenderPipelineState> p=[dev newRenderPipelineStateWithDescriptor:desc error:&err];
    if(!p) die(err.localizedDescription);
    return p;
}
static id<MTLComputePipelineState> computeState(id<MTLDevice> dev,id<MTLLibrary> lib,NSString *name) {
    NSError *err=nil;
    auto state=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
    if(!state) die(err.localizedDescription);
    return state;
}
static void grid(id<MTLComputeCommandEncoder> enc,int w,int h) {
    [enc dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
    [enc endEncoding];
}
static float smooth(float a,float b,float x) {
    float t=std::clamp((x-a)/(b-a),0.f,1.f);
    return t*t*(3-2*t);
}
static float radicalInverse(int n,int base) {
    float r=0, f=1.f/base;
    while(n) {r+=(n%base)*f; n/=base; f/=base;}
    return r;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        if(argc!=9) die(@"renderer DATA SHADER WIDTH HEIGHT LENS_SAMPLES FIRST LAST STEP");
        auto dir=[NSString stringWithUTF8String:argv[1]];
        auto file=[&](NSString *s) {return [dir stringByAppendingPathComponent:s];};
        const int width=atoi(argv[3]),height=atoi(argv[4]),samples=atoi(argv[5]);
        const int first=atoi(argv[6]),last=atoi(argv[7]),step=atoi(argv[8]);
        NSError *err=nil;
        NSDictionary *desc=[NSJSONSerialization JSONObjectWithData:readFile(file(@"scene.json")) options:0 error:&err];
        int frameCount=[desc[@"frames"] intValue], nInstances=[desc[@"instanceCount"] intValue];
        if(width<16||height<16||samples<1||last>=frameCount||first<0||last<first||step<1) die(@"Invalid render range");
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        if(!dev) die(@"Metal device unavailable. Run on a Mac with a GPU accessible to this process.");
        auto shader=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]
                               encoding:NSUTF8StringEncoding error:&err];
        if(!shader) die(err.localizedDescription);
        auto lib=[dev newLibraryWithSource:shader options:nil error:&err];
        if(!lib) die(err.localizedDescription);
        auto queue=[dev newCommandQueue];
        auto subjectPipeline=pipeline(dev,lib,@"objectVertex",@"subjectPixel");
        auto fieldPipeline=pipeline(dev,lib,@"objectVertex",@"fieldPixel",true);
        auto skyPipeline=pipeline(dev,lib,@"fullscreen",@"skyPixel",true);
        auto shadowPipeline=pipeline(dev,lib,@"shadowVertex",nil);
        auto blur=computeState(dev,lib,@"blurField"),acc=computeState(dev,lib,@"accumulate"),finish=computeState(dev,lib,@"finish");
        auto depDesc=[MTLDepthStencilDescriptor new];
        depDesc.depthCompareFunction=MTLCompareFunctionLess; depDesc.depthWriteEnabled=YES;
        auto depthState=[dev newDepthStencilStateWithDescriptor:depDesc];
        auto getBuffer=[&](NSString *p){
            NSData *d=readFile(file(p));
            return [dev newBufferWithBytes:d.bytes length:d.length options:MTLResourceStorageModeShared];
        };
        std::vector<Group> groups;
        id<MTLBuffer> dummy=[dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        for(NSDictionary *m in desc[@"meshes"]) {
            NSString *name=m[@"name"];
            Group g;
            g.vertices=getBuffer([name stringByAppendingString:@".verts"]);
            g.animatedFrames=[m[@"animatedFrames"] unsignedIntegerValue];
            g.animation=nil;
            if(g.animatedFrames) {
                NSString *path=file([name stringByAppendingString:@".frames"]);
                g.animation=[NSData dataWithContentsOfFile:path options:NSDataReadingMappedAlways error:&err];
                if(g.animation.length!=g.vertices.length*g.animatedFrames)
                    die([NSString stringWithFormat:@"Incomplete surface animation for %@", name]);
            }
            g.indices=getBuffer([name stringByAppendingString:@".tris"]);
            g.morphs=[m[@"morph"] boolValue]?getBuffer([name stringByAppendingString:@".morph"]):dummy;
            g.indexCount=[m[@"indices"] unsignedIntegerValue];g.firstInstance=[m[@"start"] unsignedIntegerValue];
            g.count=[m[@"instances"] unsignedIntegerValue];g.field=[m[@"layer"] isEqualToString:@"field"];
            groups.push_back(g);
        }
        auto allInst=getBuffer(@"instances.bin");
        NSData *camData=readFile(file(@"cameras.bin"));
        if(camData.length!=frameCount*sizeof(Camera)||allInst.length!=size_t(frameCount)*nInstances*80)
            die(@"Truncated animation data");
        const Camera *cameras=(const Camera*)camData.bytes;
        const auto rt=MTLTextureUsageRenderTarget, sr=MTLTextureUsageShaderRead, sw=MTLTextureUsageShaderWrite;
        auto background=texture(dev,MTLPixelFormatRGBA16Float,width,height,rt|sr,true);
        auto ranges=texture(dev,MTLPixelFormatR16Float,width,height,rt|sr,true);
        auto zBuf=texture(dev,MTLPixelFormatDepth32Float,width,height,rt);
        auto blurred=texture(dev,MTLPixelFormatRGBA16Float,width,height,sr|sw);
        auto subject=texture(dev,MTLPixelFormatRGBA16Float,width,height,rt|sr);
        auto sum=texture(dev,MTLPixelFormatRGBA16Float,width,height,sr|sw);
        auto output=texture(dev,MTLPixelFormatRGBA8Unorm,width,height,sw);
        const int shadowSize=width>=1400?2048:1280;
        auto shadow=texture(dev,MTLPixelFormatDepth32Float,shadowSize,shadowSize,rt|sr);
        auto north=texture(dev,MTLPixelFormatDepth32Float,1024,1024,rt|sr);
        auto front=texture(dev,MTLPixelFormatDepth32Float,1024,1024,rt|sr);
        size_t rowBytes=(size_t(width)*4+255)&~size_t(255);
        auto readback=[dev newBufferWithLength:rowBytes*height options:MTLResourceStorageModeShared];
        fprintf(stderr,"Rendering %d–%d on %s, %d aperture samples\n",first,last,dev.name.UTF8String,samples);
        for(int frame=first;frame<=last;frame+=step) @autoreleasepool {
            for(const auto &g:groups) {
                if(!g.animatedFrames) continue;
                NSUInteger pose=std::min<NSUInteger>(frame,g.animatedFrames-1);
                const uint8_t *base=static_cast<const uint8_t *>(g.animation.bytes);
                memcpy(g.vertices.contents,base+pose*g.vertices.length,g.vertices.length);
            }
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            Frame f{};
            f.camera=cameras[frame];
            f.previousCamera=cameras[std::max(0,frame-1)];
            f.size={float(width),float(height),1.f/width,1.f/height};
            float t=f.camera.forwardTime.w;
            // The low sun moves gradually while a cloud crosses the meadow during senescence.
            float day=smooth(1.0,6.70,t);
            float cloud=smooth(2.84,4.36,t)*(1-smooth(5.36,7.63,t));
            float dawn=smooth(7.10,10.80,t);
            simd_float3 sunlight=simd_normalize(simd_make_float3(.67f+.21f*day-.12f*dawn,
                                               .54f+.14f*dawn,.64f-.22f*day+.24f*dawn));
            f.sun={sunlight.x,sunlight.y,sunlight.z,1.30f-.52f*cloud+.05f*dawn};
            f.shadowOrigin={.1f,0,21.3f,0};f.counter={0,(unsigned)samples,(unsigned)frame,0};
            auto draw=[&](id<MTLRenderCommandEncoder> enc,bool field) {
                [enc setVertexBytes:&f length:sizeof(f) atIndex:3];
                [enc setVertexBuffer:allInst offset:size_t(frame)*nInstances*80 atIndex:1];
                [enc setVertexBuffer:allInst offset:size_t(std::max(0,frame-1))*nInstances*80 atIndex:4];
                [enc setDepthStencilState:depthState];
                [enc setCullMode:MTLCullModeNone];
                for(const Group &g:groups) {
                    if(g.field!=field) continue;
                    // Visibility is shared by each mesh group during flower development.
                    const float *control=(const float*)((const char*)allInst.contents+(size_t(frame)*nInstances+g.firstInstance)*80);
                    if(control[19]<.5f) continue;
                    [enc setVertexBuffer:g.vertices offset:0 atIndex:0];[enc setVertexBuffer:g.morphs offset:0 atIndex:2];
                    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:g.indexCount
                         indexType:MTLIndexTypeUInt32 indexBuffer:g.indices indexBufferOffset:0
                         instanceCount:g.count baseVertex:0 baseInstance:g.firstInstance];
                }
            };
            const V4 daylight=f.sun;
            auto drawDepth=[&](id<MTLTexture> tex,V4 direction) {
                f.sun=direction;
                auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
                depthAttachment(pass.depthAttachment,tex,true);
                auto enc=[cmd renderCommandEncoderWithDescriptor:pass];
                [enc setRenderPipelineState:shadowPipeline];draw(enc,false);[enc endEncoding];
            };
            drawDepth(shadow,daylight);
            drawDepth(north,V4{-.442326f,.147442f,.884652f,0});
            drawDepth(front,V4{.214445f,-.653071f,.726302f,0});
            f.sun=daylight;
            auto bgPass=[MTLRenderPassDescriptor renderPassDescriptor];
            colorAttachment(bgPass.colorAttachments[0],background,MTLClearColorMake(0,0,0,0),false);
            colorAttachment(bgPass.colorAttachments[1],ranges,MTLClearColorMake(1./2300.,0,0,0),false);
            depthAttachment(bgPass.depthAttachment,zBuf);
            auto bg=[cmd renderCommandEncoderWithDescriptor:bgPass];
            [bg setRenderPipelineState:skyPipeline];[bg setFragmentBytes:&f length:sizeof(f) atIndex:3];
            [bg drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [bg setRenderPipelineState:fieldPipeline];draw(bg,true);[bg endEncoding];
            auto mip=[cmd blitCommandEncoder];[mip generateMipmapsForTexture:background];[mip generateMipmapsForTexture:ranges];[mip endEncoding];
            auto defocus=[cmd computeCommandEncoder];[defocus setComputePipelineState:blur];
            [defocus setTexture:background atIndex:0];[defocus setTexture:ranges atIndex:1];[defocus setTexture:blurred atIndex:2];
            [defocus setBytes:&f length:sizeof(f) atIndex:0];grid(defocus,width,height);
            for(int j=0;j<samples;j++) {
                float r=sqrtf((j+.5f)/samples),a=j*2.39996323f+.39f;
                f.lensSample={r*cosf(a),r*sinf(a),radicalInverse(j+1,2)-.5f,radicalInverse(j+1,3)-.5f};
                f.counter.x=j;
                // The seed release plays in real time. Integrate a 180-degree shutter
                // together with the lens without blurring the time-lapse interval.
                f.counter.w=(unsigned)(65535.f*.5f*smooth(14.86,15.59,t)*radicalInverse(j+1,5));
                auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
                colorAttachment(pass.colorAttachments[0],subject,MTLClearColorMake(0,0,0,0));
                depthAttachment(pass.depthAttachment,zBuf);
                auto enc=[cmd renderCommandEncoderWithDescriptor:pass];
                [enc setRenderPipelineState:subjectPipeline];[enc setFragmentBytes:&f length:sizeof(f) atIndex:3];
                [enc setFragmentTexture:shadow atIndex:0];[enc setFragmentTexture:north atIndex:1];
                [enc setFragmentTexture:front atIndex:2];draw(enc,false);[enc endEncoding];
                auto integrate=[cmd computeCommandEncoder];[integrate setComputePipelineState:acc];
                [integrate setTexture:subject atIndex:0];[integrate setTexture:sum atIndex:1];
                [integrate setBytes:&f length:sizeof(f) atIndex:0];grid(integrate,width,height);
            }
            auto end=[cmd computeCommandEncoder];[end setComputePipelineState:finish];
            [end setTexture:blurred atIndex:0];[end setTexture:sum atIndex:1];[end setTexture:output atIndex:2];
            [end setBytes:&f length:sizeof(f) atIndex:0];grid(end,width,height);
            auto transfer=[cmd blitCommandEncoder];
            [transfer copyFromTexture:output sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                sourceSize:MTLSizeMake(width,height,1) toBuffer:readback destinationOffset:0
                destinationBytesPerRow:rowBytes destinationBytesPerImage:rowBytes*height];
            [transfer endEncoding];[cmd commit];[cmd waitUntilCompleted];
            if(cmd.status==MTLCommandBufferStatusError) die(cmd.error.localizedDescription);
            if(rowBytes==size_t(width)*4) {
                if(fwrite(readback.contents,1,rowBytes*height,stdout)!=rowBytes*height) return 2;
            } else for(int y=0;y<height;y++)
                if(fwrite((uint8_t*)readback.contents+y*rowBytes,4,width,stdout)!=size_t(width)) return 2;
            if((frame-first)%24==0 || frame+step>last) {
                fprintf(stderr,"Frame %d/%d\n",frame,last);fflush(stderr);
            }
        }
    }
    return 0;
}
