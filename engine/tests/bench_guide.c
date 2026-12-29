#include "h3_video_encoder.h"
#include "h3_ffmpeg.h"
#include "h3_host.h"
#include "h3_latent.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <sys/stat.h>

static double now(void) {
    struct timespec s;
    clock_gettime(CLOCK_MONOTONIC,&s);
    return (double)s.tv_sec + (double)s.tv_nsec * 1e-9;
}
static double begin;
static void progress(int tile, int total, void *opaque) {
    (void)opaque;
    fprintf(stderr, "tile %d/%d in %.3f\n", tile,total,now()-begin);
}
int main(int argc,char **argv) {
    if (argc!=6) { fprintf(stderr, "Usage: bench_guide input.mp4 width height frames output.guide\n");return 2; }
    int w=atoi(argv[2]),h=atoi(argv[3]),n=atoi(argv[4]);
    if(w<32||h<32||w%32||h%32||w>1344||h>1344||n<1||n>362)return 2;
    struct stat st;
    if(!stat(argv[5],&st))return 2;
    char err[1024]={0}; float *pixels=NULL;
    if (!h3_ffmpeg_read_video_range_f32(argv[1],w,h,0,n,&pixels,err,sizeof(err))) {
        fprintf(stderr,"%s\n",err);return 1;
    }
    h3_video_latent out={0};
    begin=now();
    const char *mode=getenv("H3_GUIDE_MODE");
    int aligned=mode && (!strcmp(mode,"aligned") || !strcmp(mode,"aligned_exact"));
    int ok=(aligned ? h3_video_vae_encode_aligned : h3_video_vae_encode)("models/Ref2VA/video_vae/source","h3_shaders.metal",pixels,n,h,w,
                               progress,NULL,&out,err,sizeof(err));
    free(pixels);
    if(!ok){fprintf(stderr,"%s\n",err);return 1;}
    size_t count=(size_t)24*out.time*out.height*out.width;
    fprintf(stderr,"guide %dx%dx%d -> %dx%dx%d wall=%.4f peak=%.3f GiB\n",w,h,n,out.width,out.height,out.time,
        now()-begin,(double)out.gpu_stats.peak_live_bytes/1073741824.);
    if(out.time!=(aligned?h3_video_latent_t(n):h3_video_encoder_latent_t(n))||out.width!=w/16||out.height!=h/16)return 1;
    for(size_t k=0;k<count;k++)if(!isfinite(out.values[k])){fprintf(stderr,"NaN detected\n");return 1;}
    ok=h3_native_write(argv[5],0x31444748,out.values,count*sizeof(float),err,sizeof(err));
    h3_video_latent_free(&out);
    if(!ok)fprintf(stderr,"%s\n",err);
    return ok?0:1;
}
