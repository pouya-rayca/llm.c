/* Reference CPU adapter. Recomputes the entire fixed-length context each pass,
 * deliberately retaining upstream's transparent memory layout. */
#define TESTING
#include "../../train_gpt2.c"
#include "../../llmc/speculative.h"

typedef struct {
    size_t target_passes;
    size_t draft_passes;
    size_t corrections;
} counters;

static void tiny(GPT2 *model, unsigned seed) {
    mt19937_state rng;
    manual_seed(&rng,seed);
    model->config=(GPT2Config){32,13,16,1,2,8};
    fill_in_parameter_sizes(model->param_sizes,model->config);
    model->params_memory=malloc_and_point_parameters(&model->params,model->param_sizes);
    for(int i=0;i<NUM_PARAMETER_TENSORS;++i) model->num_parameters+=model->param_sizes[i];
    normal_(model->params_memory,model->num_parameters,0.f,.2f,&rng);
    for(int i=0;i<model->config.channels;++i) {
        model->params.ln1w[i]=1;
        model->params.ln2w[i]=1;
        model->params.lnfw[i]=1;
    }
}

static int decode(GPT2 *target, GPT2 *draft, int *tokens, int prefix,
                  int length, int lookahead, unsigned seed, counters *stats) {
    int vocab=target->config.vocab_size;
    int stride=target->config.padded_vocab_size;
    int draft_stride=draft->config.padded_vocab_size;
    if(vocab!=draft->config.vocab_size || vocab<=0 || stride<vocab ||
       draft_stride<vocab || prefix<1 || prefix>=length || lookahead<1 ||
       lookahead>64 || length>target->config.max_seq_len ||
       length>draft->config.max_seq_len) return 1;
    for(int i=0;i<prefix;++i) if(tokens[i]<0||tokens[i]>=vocab) return 1;
    mt19937_state random;
    manual_seed(&random,seed);
    float *q=mallocCheck((size_t)lookahead*stride*sizeof(float));
    int status=0;
    while(prefix<length) {
        int n=length-prefix-1;
        if(n>lookahead) n=lookahead;
        double coins[65];
        int output[65];
        for(int i=0;i<n;++i) {
            gpt2_forward(draft,tokens,NULL,1,length);
            stats->draft_passes++;
            float *row=q+(size_t)i*stride;
            memcpy(row,draft->acts.probs+(size_t)(prefix+i-1)*draft_stride,vocab*sizeof(float));
            double coin=randfloat64(&random);
            spec_result one;
            status=spec_verify(row,NULL,NULL,&coin,0,vocab,stride,tokens+prefix+i,&one);
            if(status) goto done;
            coins[i]=randfloat64(&random);
        }
        coins[n]=randfloat64(&random);
        gpt2_forward(target,tokens,NULL,1,length);
        stats->target_passes++;
        const float *p=target->acts.probs+(size_t)(prefix-1)*stride;
        spec_result result;
        status=spec_verify(p,q,tokens+prefix,coins,n,vocab,stride,output,&result);
        if(status) goto done;
        memcpy(tokens+prefix,output,result.produced*sizeof(int));
        prefix+=(int)result.produced;
        stats->corrections+=result.correction;
        /* Discard stale speculative suffix after a rejection. */
        memset(tokens+prefix,0,(length-prefix)*sizeof(int));
    }
done:
    free(q);
    return status;
}

int main(int argc,char **argv) {
    GPT2 target={0},draft={0};
    int tokens[32]={0};
    counters s={0};
    if(argc==1) {
        tiny(&target,13);
        tiny(&draft,13);
        if(decode(&target,&draft,tokens,1,32,4,42,&s) ||
           s.corrections!=0 || s.target_passes!=7) return 1;
        gpt2_free(&draft);
        draft=(GPT2){0};
        tiny(&draft,27);
        s=(counters){0};
        memset(tokens,0,sizeof(tokens));
    } else if(argc==3) {
        gpt2_build_from_checkpoint(&target,argv[1]);
        gpt2_build_from_checkpoint(&draft,argv[2]);
    } else {
        fprintf(stderr,"usage: %s [target.bin draft.bin]\n",argv[0]);
        return 2;
    }
    int status=decode(&target,&draft,tokens,1,32,4,42,&s);
    if(!status) {
        printf("target passes %zu, draft passes %zu, corrections %zu\n",
               s.target_passes,s.draft_passes,s.corrections);
        for(int i=0;i<32;++i) printf("%d%c",tokens[i],i==31?'\n':' ');
    }
    gpt2_free(&target);
    gpt2_free(&draft);
    return status;
}
