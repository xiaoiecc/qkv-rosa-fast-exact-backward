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
// Maintain a block of independent plane states while streaming each
// row. Dots use four partial sums and an ordered final reduction.
struct BinDot {
    double lo[4]{},hi[4]{};
    double zero()const {return (lo[0]+lo[1])+(lo[2]+lo[3]);}
    double one()const {return (hi[0]+hi[1])+(hi[2]+hi[3]);}
    void dot(int b,const double *x,const double *y,const double *v){
        int j=0;
        for(;j<=b-4;j+=4)
            for(int k=0;k<4;++k) {
                lo[k]+=x[j+k]*v[j+k];hi[k]+=y[j+k]*v[j+k];
            }
        for(;j<b;++j){lo[0]+=x[j]*v[j];hi[0]+=y[j]*v[j];}
    }
};
inline void add_plane_moment(int n,int b,const uint64_t* q,const uint64_t* k,
        const double* amplitude,const PlaneInputs& inputs,double* out,int start,int stop,bool packed) {
    const double p=std::ldexp(1.,1-b);
    const int tile=std::min(8,stop-start);
    std::vector<double> read(size_t(n)*tile),state(2*b*tile),one_bit(b==1?n:0);
    auto value=inputs.value.data(),adj=inputs.adj.data();
    int width=packed?stop-start:b,base=packed?start:0;
    for(int block=start;block<stop;block+=tile) {
        int last=std::min(stop,block+tile);
        std::fill(state.begin(),state.end(),0.);
        for(int t=1;t<n;++t) {
            const int x=t*b;
            for(int i=block;i<last;++i) {
                const int h=int((k[t-1]>>i)&1),u=i-block;
                double *s=state.data()+u*2*b,*chosen=s+h*b;
                if(b==1)one_bit[t]=*chosen;
                for(int j=0;j<b;++j)chosen[j]+=value[x+j]-p*chosen[j];
                BinDot acc;
                acc.dot(b,s,s+b,adj+x);
                double zero=acc.zero(),one=acc.one();
                out[t*width+i-base]+=one-zero;
                read[t*tile+u]=((q[t]>>i)&1)?one:zero;
            }
        }
        std::fill(state.begin(),state.end(),0.);
        double cross[8][2]={};
        const double factor=b==1?0.:p/(1.-p);
        for(int t=n-1;t>=1;--t) {
            const int x=t*b;
            for(int i=block;i<last;++i) {
                const int r=int((q[t]>>i)&1),h=int((k[t-1]>>i)&1),u=i-block;
                double *s=state.data()+u*2*b,*query=s+r*b,*key=s+h*b;
                for(int j=0;j<b;++j)query[j]+=adj[x+j];
                BinDot acc;
                acc.dot(b,s,s+b,value+x);
                double write[]={acc.zero(),acc.one()};
                // Read and write are the two boundary terms in the
                // forward-state / reverse-adjoint dot product. At b=1
                // the written bin has zero multiplier. Use its saved
                // scalar directly in place of division.
                cross[u][r]+=read[t*tile+u];
                cross[u][h]-=write[h];
                write[1-h]-=p*cross[u][1-h];
                write[h]-=b==1?*key*one_bit[t]:factor*cross[u][h];
                out[(n+t-1)*width+i-base]+=write[1]-write[0];
                for(int j=0;j<b;++j) {
                    out[2*n*width+x+j]+=2.*amplitude[j]*key[j];
                    key[j]*=1.-p;
                }
            }
        }
    }
}
} // namespace rosa_differences
