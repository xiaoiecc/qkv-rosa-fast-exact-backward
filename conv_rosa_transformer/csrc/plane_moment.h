#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rosa_differences {

// Average over conditioning on one complete Q/K bit plane at a time.
// Given the plane, an agreeing key independently matches with probability
// p=2^(1-b). Store each of the two recency sums divided by p, so no tiny
// probability is subtracted from one to compute a normalization constant.
// The zero-null model uses the actual signed V payloads as fixed values.
inline void add_plane_moment(int n,int b,const uint64_t* q,const uint64_t* k,
        const uint8_t* v,const double* amplitude,const double* g,double* out) {
    const int m=n*b;
    const double p=std::ldexp(1.,1-b);
    std::vector<double> scale(n),positive(m),negative(m),state(2*b),value(m),adj(m);
    double a=0.;
    for(int t=1;t<n;++t) {
        a=1.+(1.-.5*p)*a;
        scale[t]=1./a/b;
        for(int j=0;j<b;++j) {
            value[t*b+j]=v[t*b+j]?amplitude[j]:-amplitude[j];
            adj[t*b+j]=g[t*b+j]*scale[t];
        }
    }
    for(int i=0;i<b;++i) {
        std::fill(state.begin(),state.end(),0.);
        for(int t=1;t<n;++t) {
            const int x=t*b;
            const int h=int((k[t-1]>>i)&1);
            double vote=out[x+i];
            double* chosen=state.data()+h*b;
            for(int j=0;j<b;++j) {
                positive[x+j]=value[x+j]-p*state[b+j];
                negative[x+j]=value[x+j]-p*state[j];
                chosen[j]+=h?positive[x+j]:negative[x+j];
                vote+=(state[b+j]-state[j])*g[x+j]*scale[t];
            }
            out[x+i]=vote;
        }
        // Reverse the two affine state updates. The difference between
        // routing into the two bins uses both pre-update innovations.
        std::fill(state.begin(),state.end(),0.);
        for(int t=n-1;t>=1;--t) {
            const int x=t*b;
            const int r=int((q[t]>>i)&1),h=int((k[t-1]>>i)&1);
            double vote=out[m+x-b+i];
            for(int j=0;j<b;++j) {
                state[r*b+j]+=adj[x+j];
                vote+=state[b+j]*positive[x+j]-state[j]*negative[x+j];
                out[2*m+x+j]+=2.*amplitude[j]*state[h*b+j];
                state[h*b+j]*=1.-p;
            }
            out[m+x-b+i]=vote;
        }
    }
}
} // namespace rosa_differences
