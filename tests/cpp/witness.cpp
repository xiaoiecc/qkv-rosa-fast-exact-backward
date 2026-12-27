// Independent unblocked recurrence. Differentiate all alignments explicitly.
#include "../../conv_rosa_transformer/csrc/witness.h"
#include <iostream>
#include <cmath>
#include <random>
#include <stdexcept>

using std::vector;
using Word=uint64_t;

static int sgn(Word x,int j) {return (x>>j)&1?1:-1;}
static void check(int n,int b,int mode,std::mt19937_64& rng) {
    const int m=n*b;
    const Word mask=~Word(0)>>(64-b);
    std::normal_distribution<double> normal;
    vector<Word> q(n),k(n);
    vector<uint8_t> v(m);
    vector<double> g(m),e(b),x(m),ref(3*m),actual(3*m);
    for(double& z:e)z=normal(rng);
    for(int t=0;t<n;t++){
        k[t]=rng()&mask;
        if(mode==1)k[t]=mask;
        if(mode==2)k[t]=k[t%5];
        q[t]=mode && t?k[t-1]:(rng()&mask);
        if(mode>=2 && t%13==0)q[t]^=Word(1)<<(rng()%b);
        for(int j=0;j<b;j++){
            int i=t*b+j;
            v[i]=rng()%2;
            x[i]=(2*v[i]-1)*e[j];
            g[i]=(mode==3 && t+1<n)?0.:normal(rng);
        }
    }
    vector<double> w(n*n),adj(n*n);
    auto f=[&](int d){return .5*((d==0)+(b+1.-d)/(b+1.));};
    auto distance=[&](int t,int r){
        int d=0;
        for(int j=0;j<b;j++)d+=sgn(q[t],j)!=sgn(k[r],j);
        return d;
    };
    for(int t=1;t<n;t++){
        double z=1.,score=0.;
        for(int r=0;r<t;r++){
            int i=t*n+r,d=distance(t,r);
            w[i]=f(d)+(!d && r?w[i-n-1]:0.);
            z+=w[i];
            for(int j=0;j<b;j++)adj[i]+=g[t*b+j]*x[(r+1)*b+j];
            score+=w[i]*adj[i];
        }
        for(int r=0;r<t;r++){
            int i=t*n+r;
            adj[i]=(adj[i]-score/z)/z;
            for(int j=0;j<b;j++)ref[2*m+(r+1)*b+j]+=w[i]*e[j]*g[t*b+j]/z;
        }
    }
    for(int t=n-1;t>0;t--)for(int r=0;r<t;r++){
        int i=t*n+r,d=distance(t,r);
        if(r && !d)adj[i-n-1]+=adj[i];
        for(int j=0;j<b;j++){
            int a=sgn(q[t],j),c=sgn(k[r],j);
            int alt=d+a*c;
            double change=w[i]-f(alt)-(!alt && r?w[i-n-1]:0.);
            ref[t*b+j]+=.5*a*adj[i]*change;
            ref[m+r*b+j]+=.5*c*adj[i]*change;
        }
    }
    uint64_t counts[2]{};
    rosa_witness::run(n,b,q.data(),k.data(),v.data(),g.data(),e.data(),actual.data(),counts);
    for(int i=0;i<3*m;i++)if(!(std::abs(actual[i]-ref[i])<=1e-10*(1.+std::abs(ref[i]))))
        throw std::logic_error("witness score differs from full recurrence");
}
int main(){
    std::mt19937_64 rng(91831);
    int streams=0;
    for(int b=1;b<=64;++b)for(int n:{0,1,2,7,21,65,131})for(int mode=0;mode<4;mode++){
        check(n,b,mode,rng);
        ++streams;
    }
    for(int b:{1,2,3,4,5,6,7,8})for(int mode=0;mode<4;mode++){
        check(385,b,mode,rng);
        ++streams;
    }
    std::cout<<"{\"streams\": "<<streams<<"}\n";
}
