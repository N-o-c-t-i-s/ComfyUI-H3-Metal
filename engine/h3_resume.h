#ifndef H3_RESUME_H
#define H3_RESUME_H

#include "h3_sampler.h"

/* Without checkpoint controls, delegate directly to the original solver. */
int h3_resume_sampler_run(h3_sampler_kind kind, const h3_sigma_schedule *schedule,
        float vs, float as, uint64_t seed, float *v, size_t nv, float *a, size_t na,
        h3_sampler_velocity evaluate, void *eo, h3_sampler_noise noise, void *no,
        h3_sampler_observe observe, void *oo, char *error, size_t size);

#endif
