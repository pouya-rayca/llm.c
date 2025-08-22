#include "speculative.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Normalize each input in double precision. This handles float rounding and
 * lets a caller supply unnormalized nonnegative weights. Padding is ignored. */
static double mass(const float *row, size_t n) {
    double sum = 0;
    for (size_t j = 0; j < n; ++j) {
        if (!isfinite(row[j]) || row[j] < 0) return -1;
        sum += row[j];
    }
    return sum;
}

static double positive_part(const float *p, const float *q, double ps,
                            double qs, size_t j) {
    double a = p[j] / ps;
    return q == NULL ? a : fmax(0.0, a - q[j] / qs);
}

/* Inverse CDF on either p itself or the normalized positive part of p-q.
 * Two passes avoid allocating a residual vocabulary for each verification. */
static int draw(const float *p, const float *q, double ps, double qs,
                size_t n, double coin) {
    double total = 0;
    for (size_t j = 0; j < n; ++j) total += positive_part(p,q,ps,qs,j);
    if (!(total > 0) || !isfinite(total)) return -1;
    double threshold = coin * total;
    int last = -1;
    for (size_t j = 0; j < n; ++j) {
        double weight = positive_part(p,q,ps,qs,j);
        if (weight == 0) continue;
        last = (int)j;
        if (threshold < weight) return last;
        threshold -= weight;
    }
    return last; /* rounding at the upper endpoint */
}

spec_status spec_verify(const float *target, const float *draft,
                        const int *proposals, const double *coins,
                        size_t count, size_t vocab, size_t stride,
                        int *output, spec_result *result) {
    if (!target || !coins || !output || !result || !vocab || stride < vocab ||
        vocab > INT_MAX || count >= SIZE_MAX / sizeof(float) / stride ||
        (count && (!draft || !proposals))) return SPEC_ARGUMENT;
    for (size_t i=0; i<=count; ++i) {
        if (!(coins[i] >= 0 && coins[i] < 1)) return SPEC_ARGUMENT;
    }
    size_t keep = 0;
    int final = -1;
    for (; keep<count; ++keep) {
        const float *p = target + keep*stride;
        const float *q = draft + keep*stride;
        int x = proposals[keep];
        if (x < 0 || (size_t)x >= vocab) return SPEC_ARGUMENT;
        double ps = mass(p,vocab), qs = mass(q,vocab);
        if (ps<=0 || qs<=0) return SPEC_PROBABILITY;
        if (q[x]==0) return SPEC_IMPOSSIBLE;
        double px = p[x]/ps, qx = q[x]/qs;
        if (px >= qx || coins[keep] < px/qx) continue;
        final = draw(p,q,ps,qs,vocab,coins[count]);
        break;
    }
    if (keep==count) {
        const float *p = target+count*stride;
        double ps = mass(p,vocab);
        if (ps<=0) return SPEC_PROBABILITY;
        final = draw(p,NULL,ps,1,vocab,coins[count]);
    }
    if (final<0) return SPEC_NUMERICAL;
    if (keep) memcpy(output,proposals,keep*sizeof(int));
    output[keep] = final;
    *result = (spec_result){keep,keep+1,keep<count};
    return SPEC_OK;
}
