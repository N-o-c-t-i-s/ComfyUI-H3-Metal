// Check all three Metal kernels against direct FP64 softmax.
// Use awkward tails, multiple heads, and both prefix and video queries.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint32_t rows, heads, prefix, radius, layer;
    float scale;
} Arguments;

static float unpack(uint16_t x) {
    uint32_t bits=(uint32_t)x<<16;
    float f;
    memcpy(&f,&bits,sizeof(f));
    return f;
}

static uint16_t sample(void) {
    static uint32_t state=42;
    state=state*1664525u+1013904223u;
    float x=(float)(state>>8)*0x1p-23f-1.0f;
    uint32_t u;
    memcpy(&u,&x,sizeof(u));
    return (uint16_t)(u>>16);
}

static int check(id<MTLDevice> device,id<MTLCommandQueue> queue,
                 id<MTLComputePipelineState> pipeline, unsigned n,unsigned step) {
    Arguments p={n,3,97,80,13,1.0f/sqrtf(128.0f)};
    size_t size=n*p.heads*128;
    id<MTLBuffer> buffers[4];
    uint16_t *ptr[4];
    for(int i=0;i<4;i++){
        buffers[i]=[device newBufferWithLength:2*size options:MTLResourceStorageModeShared];
        if(!buffers[i])return 1;
        ptr[i]=buffers[i].contents;
        for(size_t j=0;j<size;j++)ptr[i][j]=i==3?0x7fc0:sample();
    }
    id<MTLCommandBuffer> command=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[command computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    for(int i=0;i<4;i++)[enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n+63)/64,p.heads,1)
         threadsPerThreadgroup:MTLSizeMake(32,4,1)];
    [enc endEncoding];[command commit];[command waitUntilCompleted];
    if(command.error){NSLog(@"%@",command.error);return 1;}
    double sq=0,norm=0,max_error=0;
    for(size_t i=0;i<size;i++)if(!isfinite(unpack(ptr[3][i])))return 1;
    for(unsigned h=0;h<p.heads;h++)for(unsigned row=0;row<n;row++){
        if(row%31 && row+4<n && row%64>1 && row%64<63)continue;
        double sum=0,values[128]={0};
        unsigned base=row/64*64,group=32*step;
        const uint16_t *q=ptr[0]+(h*n+row)*128;
        for(unsigned k=0;k<n;k++){
            unsigned offset=k/group*group;
            unsigned weight=1;
            if(step>1 && base>=p.prefix && offset>=p.prefix && offset+group<=n &&
               (offset+group+p.radius<=base || offset>=base+64+p.radius)){
                uint32_t hash=(offset/group*2654435761u)^(h*2246822519u)^(p.layer*3266489917u);
                if((k%step)!=((hash^(hash>>16))%step))continue;
                weight=step;
            }
            const uint16_t *key=ptr[1]+(h*n+k)*128,*v=ptr[2]+(h*n+k)*128;
            double dot=0;
            for(unsigned d=0;d<128;d++)dot+=unpack(q[d])*(double)unpack(key[d]);
            double w=weight*exp(dot*p.scale);
            sum+=w;
            for(unsigned d=0;d<128;d++)values[d]+=w*unpack(v[d]);
        }
        for(unsigned d=0;d<128;d++){
            double expected=values[d]/sum;
            double delta=unpack(ptr[3][(row*p.heads+h)*128+d])-expected;
            sq+=delta*delta;norm+=expected*expected;
            max_error=fmax(max_error,fabs(delta));
        }
    }
    double rel=sqrt(sq/norm);
    printf("stride %u rows %u relative L2 %.6f max abs %.6f\n",step,n,rel,max_error);
    return !(rel<0.006 && max_error<0.004);
}
int main(void) {
 @autoreleasepool {
    NSError *error=nil;
    NSString *source=[NSString stringWithContentsOfFile:@"h3_attention.metal"
                                               encoding:NSUTF8StringEncoding error:&error];
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q=[device newCommandQueue];
    id<MTLLibrary> lib=source?[device newLibraryWithSource:source options:nil error:&error]:nil;
    if(!lib){NSLog(@"%@",error);return 1;}
    for(unsigned step=1;step<=4;step*=2){
        id<MTLFunction> f=[lib newFunctionWithName:[NSString stringWithFormat:@"h3_attention_%u",step]];
        if(!f)return 1;
        id<MTLComputePipelineState> pipe=[device newComputePipelineStateWithFunction:f error:&error];
        if(!pipe){NSLog(@"%@",error);return 1;}
        unsigned lengths[]={128,513,1024,2079,2098};
        for(unsigned i=0;i<5;i++)if(check(device,q,pipe,lengths[i],step))return 1;
    }
    return 0;
 }
}
