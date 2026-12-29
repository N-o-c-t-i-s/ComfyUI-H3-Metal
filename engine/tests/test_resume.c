/* CPU-only equivalence tests for the original sampler and the pause/resume path. */
#include "h3_resume.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

typedef struct { int position; int pause_at; const char *pause; } test_data;

static int model(int step,const float *v,const float *a,float *dv,float *da,
                 void *opaque,char *e,size_t z) {
    (void)e;(void)z;
    test_data *data=opaque;
    assert(step==data->position);
    for(int k=0;k<13;k++) dv[k]=.02f*(float)(k+step)-.15f*v[k]+.05f*a[2];
    for(int k=0;k<7;k++) da[k]=.03f*(float)(k-step)-.12f*a[k]+.03f*v[1];
    data->position++;
    if(data->position==data->pause_at) {
        int fd=open(data->pause,O_CREAT|O_WRONLY|O_EXCL,0600);
        assert(fd>=0 && close(fd)==0);
    }
    return 1;
}

static void clear_settings(void) {
    static const char *keys[]={"H3_RESUME_INPUT","H3_RESUME_OUTPUT","H3_RESUME_ID","H3_RESUME_EVERY",
        "H3_RESUME_PAUSE","H3_RESUME_VERIFY_FROM","H3_RESUME_WITNESS",NULL};
    for(int k=0;keys[k];k++)unsetenv(keys[k]);
}

int main(void) {
    char tmp[]="/tmp/h3-cpu-check-XXXXXX";
    assert(mkdtemp(tmp) && !chdir(tmp));
    const char *key="77770c9d4d10161446eef8f793ea624cdcd34345178e9ebe39bfc92148a8ec12";
    const char *bad="87770c9d4d10161446eef8f793ea624cdcd34345178e9ebe39bfc92148a8ec12";
    static const h3_sampler_kind kinds[]={H3_SAMPLER_EULER,H3_SAMPLER_RES_MULTISTEP,H3_SAMPLER_LCM,H3_SAMPLER_ER_SDE};
    for(size_t k=0;k<sizeof(kinds)/sizeof(kinds[0]);k++) {
        clear_settings();
        h3_sigma_schedule schedule={0};
        assert(h3_scheduler_build(H3_SCHEDULER_SIMPLE,40,12,3,&schedule));
        assert(h3_sampler_schedule_prepare(kinds[k],12,3,&schedule));
        float ref[20],actual[20];
        for(int i=0;i<20;i++)ref[i]=actual[i]=(float)(i-11)*.009f;
        char e[1024]={0};
        test_data state={0,-1,"pause"};
#define STEP(f,a) f(kinds[k],&schedule,12,3,42,a,13,a+13,7,model,&state,NULL,NULL,NULL,NULL,e,sizeof(e))
        assert(STEP(h3_sampler_run,ref) && state.position==40);
        state=(test_data){0,26,"pause"};
        setenv("H3_RESUME_ID",key,1);
        setenv("H3_RESUME_OUTPUT","first",1);
        setenv("H3_RESUME_PAUSE","pause",1);
        setenv("H3_RESUME_EVERY","33",1);
        assert(!STEP(h3_resume_sampler_run,actual) && state.position==26 && !unlink("pause"));
        memset(actual,0,sizeof(actual));
        setenv("H3_RESUME_INPUT","first",1);
        setenv("H3_RESUME_OUTPUT","second",1);
        setenv("H3_RESUME_ID",bad,1);
        assert(!STEP(h3_resume_sampler_run,actual) && state.position==26);
        setenv("H3_RESUME_ID",key,1);
        state.pause_at=29;
        assert(!STEP(h3_resume_sampler_run,actual) && state.position==29 && !unlink("pause"));
        setenv("H3_RESUME_INPUT","second",1);
        setenv("H3_RESUME_OUTPUT","final",1);
        if(!k) {
            state.position=26;
            state.pause_at=-1;
            setenv("H3_RESUME_VERIFY_FROM","first",1);
            setenv("H3_RESUME_WITNESS","check",1);
        }
        assert(STEP(h3_resume_sampler_run,actual) && state.position==40);
        assert(!memcmp(ref,actual,sizeof(actual)));
        if(!k) {
            FILE *a=fopen("second","rb"),*b=fopen("check","rb");
            assert(a && b);
            int byte=0;
            do { byte=fgetc(a);assert(byte==fgetc(b)); } while(byte!=EOF);
            fclose(a);fclose(b);unlink("check");
        }
        clear_settings();
        setenv("H3_RESUME_ID",key,1);
        setenv("H3_RESUME_INPUT","final",1);
        setenv("H3_RESUME_OUTPUT","other",1);
        memset(actual,0,sizeof(actual));
        assert(STEP(h3_resume_sampler_run,actual) && state.position==40);
        assert(!memcmp(ref,actual,sizeof(actual)));
        FILE *fp=fopen("second","r+b");
        assert(fp && !fseek(fp,-1,SEEK_END));
        int byte=fgetc(fp);
        assert(!fseek(fp,-1,SEEK_END) && fputc(byte^1,fp)!=EOF && !fclose(fp));
        setenv("H3_RESUME_INPUT","second",1);
        assert(!STEP(h3_resume_sampler_run,actual) && state.position==40);
        unlink("first");unlink("second");unlink("final");
        printf("%s: original and resumed AV arrays are bit-identical. Invalid state rejected.\n",h3_sampler_name(kinds[k]));
#undef STEP
    }
    assert(!chdir("/") && !rmdir(tmp));
    return 0;
}
