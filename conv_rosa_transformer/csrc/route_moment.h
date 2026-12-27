#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rosa_differences {

// VJP of the normalized one-symbol route moment. The value stream starts
// at index 1. Row t sees K[t-1] paired with V[t]. P and B denote unnormalized
// sums. Only the innovations and normalizers need to survive the forward scan.
// Add in increasing-bit coordinates, before the layer's logit multiplier.
inline void add_route_moment(int n,int b,const uint64_t* q,const uint64_t* k,
                             const uint8_t* v,const double* amplitude,const double* g,
                             double scale,double* out) {
    const int m=n*b;
    const double p=std::ldexp(1.,-b),a=1.-p;
    std::vector<double> P(b),B(b*b),u(m),factor(n);
    auto sign=[](uint64_t word,int j){return ((word>>j)&1)?1.:-1.;};
    double normalizer=0.;
    for(int t=1;t<n;++t) {
        const int x=t*b;
        normalizer=1.+a*normalizer;
        factor[t]=scale/normalizer;
        for(int j=0;j<b;++j) {
            const double value=(2*int(v[x+j])-1)*amplitude[j];
            u[x+j]=value-p*P[j];
            P[j]+=u[x+j];
        }
        for(int i=0;i<b;++i) {
            const double key=sign(k[t-1],i);
            double sum=0.;
            for(int j=0;j<b;++j) {
                double& cell=B[i*b+j];
                cell=a*cell+key*u[x+j];
                sum+=cell*g[x+j];
            }
            out[x+i]+=sum*(factor[t]/b);
        }
    }
    // Reuse P,B for their adjoints. A single reverse scan supplies K and V.
    std::fill(P.begin(),P.end(),0.);
    std::fill(B.begin(),B.end(),0.);
    std::vector<double> du(b);
    for(int t=n-1;t>0;--t) {
        const int x=t*b;
        std::fill(du.begin(),du.end(),0.);
        for(int i=0;i<b;++i) {
            const double query=sign(q[t],i)*factor[t]/b,key=sign(k[t-1],i);
            double sum=0.;
            for(int j=0;j<b;++j) {
                double& cell=B[i*b+j];
                cell=a*cell+query*g[x+j];
                sum+=cell*u[x+j];
                du[j]+=key*cell;
            }
            out[m+x-b+i]+=sum;
        }
        for(int j=0;j<b;++j) {
            P[j]+=factor[t]*g[x+j];
            out[2*m+x+j]+=amplitude[j]*(P[j]+du[j]);
            P[j]=a*P[j]-p*du[j];
        }
    }
}
} // namespace rosa_differences
