/*
 * H3 explicit-grid checkpoint adapter for the ordinary Metal inference path.
 * Keep the engine, solver and model unmodified. The caller supplies the
 * identity computed by checkpoint.fingerprint() for the matching original run.
 */
#include "h3_resume.h"
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail_state(char *error, size_t size, const char *message) {
    if (error && size) snprintf(error, size, "%s", message);
    return 0;
}

static int bind_request(h3_sampler_config *config, const char *id) {
    if (!id || strlen(id) != 64) return 0;
    for (size_t i = 0; i < 64; ++i) if (!isxdigit((unsigned char)id[i])) return 0;
    for (size_t i = 0; i < 32; ++i)
        if (sscanf(id + 2*i, "%2hhx", &config->request_digest[i]) != 1) return 0;
    return 1;
}

static int save_current(h3_sampler_state *state, const char *file, char *error, size_t size) {
    if (!h3_sampler_state_save(state, file, error, size)) return 0;
    const h3_sampler_config *config = h3_sampler_state_config(state);
    h3_sampler_state *check = h3_sampler_state_load(file, config, error, size);
    if (!check) return 0;
    int ok = h3_sampler_state_step(check) == h3_sampler_state_step(state) &&
        !memcmp(h3_sampler_state_video(state), h3_sampler_state_video(check),
                config->video_count * sizeof(float)) &&
        !memcmp(h3_sampler_state_audio(state), h3_sampler_state_audio(check),
                config->audio_count * sizeof(float));
    h3_sampler_state_free(check);
    if (!ok) return fail_state(error, size, "The stored H3 state differs from the active sampler.");
    fprintf(stderr, "\nh3 checkpoint: saved %d/%d\n", h3_sampler_state_step(state), config->schedule.steps);
    return 1;
}

/* This entry is used only by the explicit-grid adapter in h3_dit.c. */
int h3_resume_sampler_run(h3_sampler_kind kind, const h3_sigma_schedule *schedule,
        float vs, float as, uint64_t seed, float *v, size_t nv, float *a, size_t na,
        h3_sampler_velocity evaluate, void *eo, h3_sampler_noise noise, void *no,
        h3_sampler_observe observe, void *oo, char *error, size_t size) {
    const char *source = getenv("H3_RESUME_INPUT");
    const char *target = getenv("H3_RESUME_OUTPUT");
    const char *marker = getenv("H3_RESUME_PAUSE");
    const char *test = getenv("H3_RESUME_VERIFY_FROM");
    const char *witness = getenv("H3_RESUME_WITNESS");
    if (!source && !target && !marker && !test && !witness)
        return h3_sampler_run(kind, schedule, vs, as, seed, v, nv, a, na,
                              evaluate, eo, noise, no, observe, oo, error, size);
    if (!schedule || !v || !a || !evaluate || noise || !target || !*target ||
        (source && (!*source || !strcmp(source,target))) || (marker && !*marker) ||
        (!!test != !!witness) || (test && (!source || kind != H3_SAMPLER_EULER ||
         !strcmp(source,test) || !strcmp(witness,source) || !strcmp(witness,target) ||
         !strcmp(test,target) || !strcmp(witness,test) || access(witness,F_OK) == 0)))
        return fail_state(error, size, "Invalid H3 checkpoint controls.");
    h3_sampler_config config = {.kind=kind, .schedule=*schedule, .video_shift=vs,
        .audio_shift=as, .seed=seed, .video_count=nv, .audio_count=na};
    if (!bind_request(&config,getenv("H3_RESUME_ID")))
        return fail_state(error, size, "A validated H3 input fingerprint is required.");
    int period=4;
    const char *option=getenv("H3_RESUME_EVERY");
    if (option) {
        char *end=NULL;
        long requested=strtol(option,&end,10);
        if (end==option || *end || requested<1 || requested>H3_MAX_STEPS)
            return fail_state(error,size,"Invalid H3 checkpoint frequency.");
        period=(int)requested;
    }
    h3_sampler_state *s = source ? h3_sampler_state_load(source,&config,error,size) :
        h3_sampler_state_start(&config,v,a,NULL,NULL,NULL,NULL,error,size);
    if (!s) return 0;
    int ok=0;
    int start=h3_sampler_state_step(s);
    if (test) {
        /* Replay a previously completed span without touching the intended resume state. */
        h3_sampler_state *earlier=h3_sampler_state_load(test,&config,error,size);
        if (!earlier) goto done;
        int first=h3_sampler_state_step(earlier);
        fprintf(stderr,"\nh3 checkpoint: validating independent span %d..%d\n",first,start);
        int checked=first<start &&
            h3_sampler_state_run(earlier,start,evaluate,eo,NULL,NULL,NULL,NULL,error,size) &&
            save_current(earlier,witness,error,size);
        int identical=checked && !memcmp(h3_sampler_state_video(s),h3_sampler_state_video(earlier),nv*sizeof(float)) &&
            !memcmp(h3_sampler_state_audio(s),h3_sampler_state_audio(earlier),na*sizeof(float));
        h3_sampler_state_free(earlier);
        if (!checked) goto done;
        fprintf(stderr,"\nh3 checkpoint: validation native AV bit-identical=%d. Continuing from the original saved state.\n",identical);
    }
    fprintf(stderr,"\nh3 checkpoint: starting %d/%d\n",start,schedule->steps);
    for (int step=start;step<schedule->steps;++step) {
        int completed=step+1;
        if (!h3_sampler_state_run(s,completed,evaluate,eo,NULL,NULL,observe,oo,error,size)) goto done;
        int pause=marker && !access(marker,F_OK);
        if (pause || !(completed%period) || completed==schedule->steps) {
            if (!save_current(s,target,error,size)) goto done;
            if (pause && completed<schedule->steps) {
                fprintf(stderr,"\nh3 checkpoint: paused after committed step %d/%d\n",completed,schedule->steps);
                fail_state(error,size,"Paused at a verified H3 checkpoint before video decode.");
                goto done;
            }
        }
    }
    memcpy(v,h3_sampler_state_video(s),nv*sizeof(float));
    memcpy(a,h3_sampler_state_audio(s),na*sizeof(float));
    ok=1;
done:
    h3_sampler_state_free(s);
    return ok;
}
