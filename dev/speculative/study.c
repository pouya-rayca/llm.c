/* A context-dependent synthetic decoder. Every target transition is known,
 * so an incorrect rejection law is visible even without model weights. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../../llmc/rand.h"
#include "../../llmc/speculative.h"

enum { V=4, PAD=8, MAX_K=16, TOKENS=120000 };
static const float target[V][V] = {
    {.6f,.2f,.1f,.1f}, {.05f,.7f,.25f,0},
    {.1f,.1f,.1f,.7f}, {.4f,.1f,.3f,.2f}
};

typedef struct {
    size_t transitions[V][V];
    size_t blocks, retained, corrections, drafted;
} stats;

static int sample(const float *row, double u) {
    double total=0;
    for(int j=0;j<V;++j) total+=row[j];
    u*=total;
    for(int j=0;j<V;++j) if((u-=row[j])<0) return j;
    return V-1;
}

static stats simulate(int k, double noise, unsigned seed) {
    mt19937_state random;
    manual_seed(&random,seed);
    stats s={0};
    int context=0, produced=0;
    while (produced < TOKENS) {
        int n=k;
        if (n>=TOKENS-produced) n=TOKENS-produced-1;
        int state=context;
        int proposal[MAX_K], output[MAX_K+1];
        double coins[MAX_K+1];
        float p[MAX_K+1][PAD]={{0}}, q[MAX_K][PAD]={{0}};
        for(int i=0;i<=n;++i) {
            memcpy(p[i],target[state],sizeof(target[state]));
            coins[i]=randfloat64(&random);
            if(i==n) break;
            for(int j=0;j<V;++j) q[i][j]=(float)((1-noise)*p[i][j]+noise/V);
            proposal[i]=sample(q[i],randfloat64(&random));
            state=proposal[i];
        }
        spec_result result;
        if(spec_verify(p[0],q[0],proposal,coins,n,V,PAD,output,&result)!=SPEC_OK) {
            fprintf(stderr,"unexpected verification failure\n");
            exit(2);
        }
        s.blocks++;
        s.retained+=result.accepted;
        s.drafted+=n;
        s.corrections+=result.correction;
        for(size_t i=0;i<result.produced;++i) {
            s.transitions[context][output[i]]++;
            context=output[i];
            produced++;
        }
    }
    return s;
}

static double worst_tv(const stats *s) {
    double worst=0;
    for(int i=0;i<V;++i) {
        size_t visits=0;
        for(int j=0;j<V;++j) visits+=s->transitions[i][j];
        if(!visits) return 1;
        double l1=0;
        for(int j=0;j<V;++j)
            l1+=fabs((double)s->transitions[i][j]/visits-target[i][j]);
        worst=fmax(worst,l1/2);
    }
    return worst;
}

int main(void) {
    puts("noise,lookahead,blocks,retained,drafted,corrections,tokens_per_block,worst_row_tv");
    for(int level=0;level<=4;++level) {
        for(int k=1;k<=MAX_K;k*=2) {
            stats s=simulate(k,level/4.,(unsigned)(733+31*level+k));
            double tv=worst_tv(&s);
            if(s.blocks+s.retained!=TOKENS || tv>.03 || (!level && s.corrections)) {
                fprintf(stderr,"failed at noise level %d and lookahead %d\n",level,k);
                return 1;
            }
            printf("%.2f,%d,%zu,%zu,%zu,%zu,%.7f,%.7f\n",level/4.,k,s.blocks,
                   s.retained,s.drafted,s.corrections,(double)TOKENS/s.blocks,tv);
        }
    }
    return 0;
}
