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
struct PlaneInputs {
    std::vector<double> value,adj;
    void init(int n,int b,const uint8_t* v,const double* amplitude,const double* g) {
        value.resize(n*b);
        adj.resize(n*b);
        double mass=0.,p=std::ldexp(1.,1-b);
        for(int t=1;t<n;++t) {
            mass=1.+(1.-.5*p)*mass;
            double scale=1./mass/b;
            for(int j=0;j<b;++j) {
                value[t*b+j]=v[t*b+j]?amplitude[j]:-amplitude[j];
                adj[t*b+j]=g[t*b+j]*scale;
            }
        }
    }
};
inline void add_plane_moment(int n,int b,const uint64_t* q,const uint64_t* k,
        const double* amplitude,const PlaneInputs& inputs,double* out,int start,int stop,bool packed) {
    const double p=std::ldexp(1.,1-b);
    std::vector<double> read(n),state(2*b),one_bit(b==1?n:0);
    auto value=inputs.value.data(),adj=inputs.adj.data();
    int width=packed?stop-start:b,base=packed?start:0;
    for(int i=start;i<stop;++i) {
        std::fill(state.begin(),state.end(),0.);
        for(int t=1;t<n;++t) {
            const int x=t*b,h=int((k[t-1]>>i)&1);
            double* chosen=state.data()+h*b;
            if(b==1)one_bit[t]=*chosen;
            double zero=0.,one=0.;
            for(int j=0;j<b;++j) {
                chosen[j]+=value[x+j]-p*chosen[j];
                one+=state[b+j]*adj[x+j];
                zero+=state[j]*adj[x+j];
            }
            out[t*width+i-base]+=one-zero;
            read[t]=((q[t]>>i)&1)?one:zero;
        }
        std::fill(state.begin(),state.end(),0.);
        double cross[2]={};
        const double factor=b==1?0.:p/(1.-p);
        for(int t=n-1;t>=1;--t) {
            const int x=t*b,r=int((q[t]>>i)&1),h=int((k[t-1]>>i)&1);
            double* query=state.data()+r*b;
            double* key=state.data()+h*b;
            double write[2]={};
            for(int j=0;j<b;++j) {
                query[j]+=adj[x+j];
                write[1]+=state[b+j]*value[x+j];
                write[0]+=state[j]*value[x+j];
                out[2*n*width+x+j]+=2.*amplitude[j]*key[j];
            }
            // With B the post-query adjoint and P the previous state,
            // cross[h] becomes (1-p)*dot(B[h],P[h]) in the written
            // bin and dot(B,P) in the other. The gain in the forward
            // read and the reverse write are the only boundary terms.
            // At b=1 the multiplier is zero, so retain the scalar P.
            cross[r]+=read[t];
            cross[h]-=write[h];
            write[1-h]-=p*cross[1-h];
            write[h]-=b==1?*key*one_bit[t]:factor*cross[h];
            out[(n+t-1)*width+i-base]+=write[1]-write[0];
            for(int j=0;j<b;++j)key[j]*=1.-p;
        }
    }
}
} // namespace rosa_differences
