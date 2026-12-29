#include "h3_host.h"
#include "h3_latent.h"
#include "h3_sampler.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(test) do { if (!(test)) { fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,#test); exit(1); } } while(0)
static void check_grid(void) {
    h3_sigma_schedule sched;
    REQUIRE(!h3_refine_schedule(0,0.3f,12,3,&sched));
    REQUIRE(!h3_refine_schedule(2,NAN,12,3,&sched));
    REQUIRE(!h3_refine_schedule(2,0,12,3,&sched));
    REQUIRE(!h3_refine_schedule(2,1,12,3,&sched));
    REQUIRE(!h3_refine_schedule(2,0.4f,12,-1,&sched));
    REQUIRE(!h3_refine_schedule(H3_MAX_STEPS+1,0.4f,12,3,&sched));
    REQUIRE(h3_refine_schedule(2,0.6316f,12,3,&sched));
    REQUIRE(sched.steps==2 && sched.video[0]==0.6316f && sched.video[1]==0.3158f && sched.video[2]==0);
    for (int n=1; n<128; ++n) {
        REQUIRE(h3_refine_schedule(n,0.42f,12,3,&sched));
        REQUIRE(sched.steps==n && sched.video[0]==0.42f && sched.video[n]==0 && sched.audio[n]==0);
        for (int i=0;i<n;++i) {
            double v=sched.video[i];
            REQUIRE(sched.video[i]>sched.video[i+1]);
            REQUIRE(sched.audio[i]>sched.audio[i+1]);
            REQUIRE(fabs(v/(4.0-3.0*v)-sched.audio[i])<1e-6);
        }
    }
}
int main(void) {
    check_grid();
    puts("Refinement grids passed");
    return 0;
}
