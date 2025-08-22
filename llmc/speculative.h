#ifndef LLMC_SPECULATIVE_H
#define LLMC_SPECULATIVE_H

#include <stddef.h>

typedef struct {
    size_t accepted;    /* draft tokens retained */
    size_t produced;    /* accepted prefix plus one sampled token */
    size_t correction;  /* one for a residual sample, zero for a bonus */
} spec_result;

typedef enum {
    SPEC_OK, SPEC_ARGUMENT, SPEC_PROBABILITY, SPEC_IMPOSSIBLE, SPEC_NUMERICAL
} spec_status;

/*
 * target has (count+1) rows and draft has count rows. Each row has stride
 * entries. Only the first vocab entries are active. Row i is conditioned on
 * proposed tokens [0,i). The caller draws proposed tokens from the draft.
 * Supply one independent uniform in [0,1) per proposal plus one final coin.
 * output has capacity count+1. Inputs and outputs must not alias each other.
 * No outputs are written on error. Use ordinary IEEE arithmetic, no fast-math.
 */
spec_status spec_verify(const float *target, const float *draft,
                        const int *proposals, const double *coins,
                        size_t count, size_t vocab, size_t stride,
                        int *output, spec_result *result);

#endif
