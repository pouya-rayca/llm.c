#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "../../llmc/speculative.h"

int main(void) {
    float p[]={1,3,NAN, 1,0,NAN, 0,1,NAN};
    float q[]={3,1,NAN, 0,4,NAN};
    int x[]={0,1}, y[]={-1,-1,-1};
    double u[]={0.9,0.2,0.7};
    spec_result r;
    assert(spec_verify(p,q,x,u,2,2,3,y,&r)==SPEC_OK);
    assert(r.produced==1 && r.correction==1 && y[0]==1 && y[1]==-1);
    u[0]=0;
    assert(spec_verify(p,q,x,u,2,2,3,y,&r)==SPEC_OK);
    assert(r.produced==2 && y[0]==0 && y[1]==0);
    assert(spec_verify(p,p,(int[]){1,0},u,2,2,3,y,&r)==SPEC_OK);
    assert(r.accepted==2 && !r.correction && y[2]==1);
    assert(spec_verify(p,NULL,NULL,u,0,2,3,y,&r)==SPEC_OK && y[0]==0);
    y[0]=42;
    assert(spec_verify(p,q,(int[]){0,0},u,2,2,3,y,&r)==SPEC_IMPOSSIBLE);
    assert(y[0]==42);
    assert(spec_verify(p,q,x,u,2,3,3,y,&r)==SPEC_PROBABILITY);
    assert(spec_verify(p,q,x,u,2,2,1,y,&r)==SPEC_ARGUMENT);
    u[0]=NAN;
    assert(spec_verify(p,q,x,u,2,2,3,y,&r)==SPEC_ARGUMENT);
    /* Exact quadrature over equal-mass cells for a rational binary example. */
    int count=0;
    for(int i=0;i<4;i++) for(int j=0;j<3;j++) {
        int token=i<3?0:1;
        double coins[]={(j+.5)/3,.5};
        assert(spec_verify(p,q,&token,coins,1,2,3,y,&r)==SPEC_OK);
        count+=y[0]==0;
    }
    assert(count==3);
    puts("speculative verification checks passed");
    return 0;
}
